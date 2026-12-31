"""Text-only room conversation experiment for Wan's latent DiT readout.

Without a proposer, Wan selects from visible, predefined reactions. With a
local Ollama proposer, Wan ranks possible utterances, not generating words.
The room and recent conversation are prompt context, not persistent pixels.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from urllib.request import Request, urlopen

DEFAULT_ROOM = (
    "A quiet living room in daylight. Two people sit facing each other across "
    "a small table. A steady medium shot shows the conversation partner's face "
    "and upper body while the visitor speaks. Natural, ordinary conversation."
)

REACTIONS = (
    "The conversation partner nods attentively, maintaining eye contact.",
    "The conversation partner gently shakes their head, disagreeing.",
    "The conversation partner looks puzzled and tilts their head.",
    "The conversation partner starts to speak and gestures thoughtfully.",
)

@dataclass(frozen=True)
class Response:
    event: str
    text: str
    kind: str


def reaction_responses():
    return [Response(event, event, "nonverbal_reaction") for event in REACTIONS]


def quoted(text):
    # Collapse newlines and use unambiguous quotation. No truncation of user content.
    return json.dumps(" ".join(text.split()), ensure_ascii=False)


def compose_scene(room, question, history=()):
    if not room.strip() or not question.strip():
        raise ValueError("room and current utterance must be nonempty")
    lines = [room.strip()]
    for previous_question, response in history:
        lines.append(f"Earlier, the visitor said {quoted(previous_question)}.")
        if response is not None:
            if response.kind == "proposed_utterance":
                lines.append(f"The conversation partner replied {quoted(response.text)}.")
            else:
                lines.append(response.event)
    lines.append(f"Now the visitor says {quoted(question)} to the seated conversation partner.")
    lines.append("The camera stays on the conversation partner as they listen.")
    return " ".join(lines)


def fit_scene(room, question, history, responses, fits):
    """Drop oldest complete prior turns if needed; never truncate current input."""
    retained = list(history)
    while True:
        scene = compose_scene(room, question, retained)
        if all(fits(f"{scene}\nThe following event occurs: {response.event}") for response in responses):
            return scene, len(retained)
        if not retained:
            raise ValueError("Current message plus room/response hypotheses exceeds Wan's text budget; shorten the message or room.")
        retained.pop(0)


def parse_utterances(obj):
    """A proposal is a candidate utterance, not a selected or verified answer."""
    if not isinstance(obj, dict) or not isinstance(obj.get("utterances"), list):
        raise ValueError("Proposer must return JSON with an utterances list")
    result, seen = [], set()
    for value in obj["utterances"]:
        if not isinstance(value, str):
            raise ValueError("Proposed utterances must be strings")
        text = " ".join(value.split())
        if not text or len(text) > 220:
            raise ValueError("Proposed utterances must contain 1–220 characters")
        if text.casefold() in seen:
            continue
        seen.add(text.casefold())
        # Same speaking behavior for all candidates: don't let an associated gesture
        # supply apparently stronger visual evidence for one of the proposed sentences.
        event = f"The conversation partner speaks calmly and says {quoted(text)}."
        result.append(Response(event, text, "proposed_utterance"))
    if not 2 <= len(result) <= 4:
        raise ValueError("Proposer must provide 2–4 distinct short utterances")
    return result


def choose_local_proposer(request_fn=urlopen):
    """Use an already-installed small Ollama model; never download anything."""
    req = Request("http://127.0.0.1:11434/api/tags")
    with request_fn(req, timeout=10) as resp:
        obj = json.loads(resp.read())
    candidates = []
    for item in obj.get("models", []):
        name, size = item.get("name"), item.get("size")
        if not isinstance(name, str) or not isinstance(size, int) or not 0 < size <= 8 * 2**30:
            continue
        if any(word in name.casefold() for word in ("embed", "all-minilm", "bge-", "rerank")):
            continue
        candidates.append((size, name))
    if not candidates:
        raise ValueError("No installed non-embedding Ollama model <=8 GiB found. Use room without --proposer, or specify an installed model.")
    return min(candidates)[1]


def propose_utterances(model, question, history, room, request_fn=urlopen):
    """Optional local text proposal, with no external judge or final answer selection."""
    system = (
        "You are a hypothesis enumerator, not the conversation partner or judge. "
        "Given a room, past exchanges, and a visitor's current words, propose 3 or 4 distinct "
        "short possible next spoken utterances by the other person. They may disagree, answer, "
        "or ask for clarification. For factual questions include meaningfully contrasting "
        "candidate answers and an uncertainty response; do not identify a correct answer. "
        "Keep each utterance natural, at most 180 characters, and use no stage directions. "
        'Return only a JSON object {"utterances":["...","...","..."]}. Do not rank or evaluate them.'
    )
    context = {"room": room, "history": [
        {"visitor": q, "reply": r.text if r else None} for q, r in history
    ], "visitor": question}
    payload = {"model": model, "messages": [{"role": "system", "content": system},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)}],
                "stream": False, "format": "json", "keep_alive": 0,
                "options": {"temperature": 0.6, "num_predict": 350}}
    req = Request("http://127.0.0.1:11434/api/chat", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    with request_fn(req, timeout=180) as resp:
        result = json.loads(resp.read())
    return parse_utterances(json.loads(result["message"]["content"]))


class RoomSession:
    def __init__(self, room=DEFAULT_ROOM, history_turns=2):
        if not room.strip() or not 0 <= history_turns <= 4:
            raise ValueError("nonempty room and history-turns between 0 and 4 required")
        self.room = room
        self.history_turns = history_turns
        self.history = []

    def reset(self):
        self.history.clear()

    def turn(self, question, responses, scorer, settings, fits, progress=None, proposer=None):
        question = question.strip()
        if not 2 <= len(responses) <= 4 or len({r.event for r in responses}) != len(responses):
            raise ValueError("room needs 2–4 distinct response hypotheses")
        scene, retained = fit_scene(self.room, question, self.history, responses, fits)
        if progress:
            progress(f"Room scene ({retained} recent turns): {scene}")
        result = scorer.ask(scene, [r.event for r in responses], settings, question, progress)
        selected = next((r for r in responses if r.event == result["answer"]), None)
        if result["answer"] is not None and selected is None:
            raise ValueError("DiT returned an unknown response hypothesis")
        result.update({"room_mode": True, "room_history_turns": retained,
                       "candidate_source": "local_ollama_proposer" if proposer else "fixed_reaction_bank",
                       "proposer_model": proposer,
                       "selected_response": None if selected is None else selected.text,
                       "response_kind": None if selected is None else selected.kind,
                       "room_candidates": [{"event": r.event, "text": r.text, "kind": r.kind} for r in responses]})
        if self.history_turns:
            self.history.append((question, selected))
            self.history = self.history[-self.history_turns:]
        return result
