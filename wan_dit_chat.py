#!/usr/bin/env python3
"""Experimental text readout of Wan's frozen video diffusion transformer.

No VAE, video frames, learned decoder, or external answer judge. The DiT ranks
candidate visual event descriptions using rectified-flow prediction errors on
its own scene-only latent rollouts. This tests plausibility, not factual truth.
"""
from __future__ import annotations

import argparse
import gc
import html
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from urllib.request import Request, urlopen

MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
REVISION = "b8fff7315c768468a5333511427288870b2e9635"
CACHE_DIR = Path(__file__).resolve().parent / ".models" / "wan"
MAX_TEXT_TOKENS = 226
MODEL_PATTERNS = ["model_index.json", "transformer/*.json", "transformer/*.safetensors",
                  "text_encoder/*.json", "text_encoder/*.safetensors", "tokenizer/*",
                  "scheduler/*.json"]


@dataclass(frozen=True)
class Settings:
    height: int = 320
    width: int = 512
    frames: int = 33
    steps: int = 16
    seeds: tuple[int, ...] = (17, 61, 103)
    sigmas: tuple[float, ...] = (0.25, 0.55, 0.8)
    guidance: float = 3.5
    flow_shift: float = 5.0
    region: str = "tail"
    min_margin: float = 0.005
    min_agreement: float = 2 / 3

    def validate(self):
        if self.height < 32 or self.width < 32 or self.height % 32 or self.width % 32:
            raise ValueError("height and width must be positive multiples of 32")
        if self.frames < 9 or (self.frames - 1) % 4:
            raise ValueError("frames must be 4k+1 and at least 9")
        if self.steps < 2 or not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("need >=2 rollout steps and distinct seeds")
        if not self.sigmas or any(not 0 < s < 1 for s in self.sigmas):
            raise ValueError("probe sigmas must lie strictly between 0 and 1")
        if not math.isfinite(self.guidance) or self.guidance < 1:
            raise ValueError("guidance must be finite and >=1")
        if not math.isfinite(self.flow_shift) or self.flow_shift <= 0:
            raise ValueError("flow shift must be finite and positive")
        if self.region not in ("tail", "all") or not 0 <= self.min_margin < 1 or not 0 < self.min_agreement <= 1:
            raise ValueError("invalid score region, margin or agreement")
        if self.patch_tokens > 4096:
            raise ValueError(f"{self.patch_tokens} patch tokens exceed the 4096-token local budget")

    @property
    def latent_shape(self):
        # Official Wan 2.2 5B latent geometry: 4x temporal, 16x spatial.
        return (1, 48, (self.frames - 1) // 4 + 1, self.height // 16, self.width // 16)

    @property
    def patch_tokens(self):
        _, _, f, h, w = self.latent_shape
        return f * (h // 2) * (w // 2)


def shifted_schedule(steps: int, shift: float):
    """Uniform u grid, shifted as Wan's flow scheduler; Euler solver."""
    return [shift * (1 - i / steps) / (1 + (shift - 1) * (1 - i / steps))
            for i in range(steps + 1)]


def prompt_set(scene: str, candidates: list[str]):
    scene = scene.strip()
    candidates = [s.strip() for s in candidates]
    if not scene or len(candidates) < 2 or any(not s for s in candidates):
        raise ValueError("provide a neutral scene and at least two nonempty candidates")
    if len(candidates) > 8:
        raise ValueError("at most eight candidates per question")
    if len(set(s.casefold() for s in candidates)) != len(candidates):
        raise ValueError("candidate descriptions must differ")
    return ["", scene] + [f"{scene}\nThe following event occurs: {c}" for c in candidates]


def summarize(candidates, by_seed, settings: Settings):
    """by_seed[seed][candidate] = averaged paired error ratio, lower is better."""
    if not by_seed or any(len(row) != len(candidates) for row in by_seed):
        raise ValueError("invalid score matrix")
    if any(not math.isfinite(x) or x < 0 for row in by_seed for x in row):
        raise ValueError("nonfinite or negative flow errors")
    scores = [mean(row[i] for row in by_seed) for i in range(len(candidates))]
    order = sorted(range(len(candidates)), key=lambda i: scores[i])
    win, runner = order[:2]
    margin = (scores[runner] - scores[win]) / max(scores[runner], 1e-8)
    votes = sum(all(row[win] < row[i] for i in range(len(candidates)) if i != win)
                for row in by_seed)
    agreement = votes / len(by_seed)
    abstain = margin < settings.min_margin or agreement < settings.min_agreement or margin <= 0
    return {"answer": None if abstain else candidates[win], "top_candidate": candidates[win],
            "abstained": abstain, "margin": margin, "seed_agreement": agreement,
            "scores": [{"candidate": candidates[i], "flow_error_ratio": scores[i],
                        "per_seed": [row[i] for row in by_seed]} for i in order],
            "seed_count": len(by_seed)}


def resolve_model(cache_dir, model_dir=None, fetch=False):
    if model_dir:
        path = Path(model_dir).expanduser().resolve()
        if not (path / "transformer" / "config.json").is_file():
            raise ValueError(f"not a Wan Diffusers checkout: {path}")
        return path
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=MODEL_ID, revision=REVISION,
                                 cache_dir=str(cache_dir), allow_patterns=MODEL_PATTERNS,
                                 local_files_only=not fetch, max_workers=2))


def predict_velocity(model, latents, sigma, embedding):
    """Official 5B TI2V expanded per-patch timesteps, uniform for text-only use."""
    import torch
    p = tuple(model.config.patch_size)
    _, _, f, h, w = latents.shape
    if f % p[0] or h % p[1] or w % p[2]:
        raise ValueError("latent shape must be divisible by the DiT patch dimensions")
    n = (f // p[0]) * (h // p[1]) * (w // p[2])
    ts = torch.full((latents.shape[0], n), sigma * 1000.0,
                    device=latents.device, dtype=torch.float32)
    return model(hidden_states=latents.to(model.dtype), timestep=ts,
                 encoder_hidden_states=embedding.to(device=latents.device, dtype=model.dtype),
                 return_dict=False)[0].float()


def latent_experiment(model, embeddings, settings, shape=None, progress=None):
    """The same noise and trajectory are used for every candidate in each probe.

    embedding order: unconditional, neutral scene, scene + candidate 1, ...
    No candidate enters the rollout. No decoding operation exists here.
    """
    import torch
    settings.validate()
    if len(embeddings) < 4:
        raise ValueError("need unconditional, scene and >=2 candidate embeddings")
    device = next(model.parameters()).device
    shape = shape or settings.latent_shape
    schedule = shifted_schedule(settings.steps, settings.flow_shift)
    tail_start = shape[2] // 2 if settings.region == "tail" else 0
    rows = []
    with torch.inference_mode():
        for seed in settings.seeds:
            generator = torch.Generator(device=device).manual_seed(seed)
            # Flow from Gaussian noise at sigma=1 to a latent scene at sigma=0.
            x = torch.randn(shape, device=device, generator=generator, dtype=torch.float32)
            for current, following in zip(schedule, schedule[1:]):
                v = predict_velocity(model, x, current, embeddings[1])
                if settings.guidance != 1:
                    u = predict_velocity(model, x, current, embeddings[0])
                    v = u + settings.guidance * (v - u)
                x = x + (following - current) * v
            x0 = x
            scores = [[] for _ in embeddings[2:]]
            for sigma in settings.sigmas:
                eps = torch.randn(shape, device=device, generator=generator, dtype=torch.float32)
                noisy = (1 - sigma) * x0 + sigma * eps
                target = eps - x0  # Flow velocity, not epsilon prediction.
                def loss(emb):
                    residual = predict_velocity(model, noisy, sigma, emb) - target
                    return residual[:, :, tail_start:].square().mean().item()
                neutral = max(loss(embeddings[1]), 1e-8)
                for idx, emb in enumerate(embeddings[2:]):
                    scores[idx].append(loss(emb) / neutral)
            rows.append([mean(s) for s in scores])
            if progress:
                progress(f"seed {seed}: {', '.join(f'{v:.5f}' for v in rows[-1])}")
    return rows


class WanReadout:
    def __init__(self, path, device="cuda", encoder_device="swap"):
        import torch
        from diffusers import WanTransformer3DModel
        from transformers import T5TokenizerFast, UMT5EncoderModel
        self.torch = torch
        self.device = torch.device(device)
        self.encoder_device = encoder_device
        self.model_path = Path(path)
        self.revision = REVISION if self.model_path.name == REVISION else None
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Full Wan readout requires a CUDA GPU; use smoke_wan.py for the CPU test")
        cap = torch.cuda.get_device_capability(self.device)
        if cap[0] < 8:
            raise RuntimeError("Use an Ampere-or-newer CUDA GPU for BF16")
        self.dtype = torch.bfloat16
        opts = dict(torch_dtype=self.dtype, low_cpu_mem_usage=True, local_files_only=True,
                    use_safetensors=True)
        # Load both to CPU. Never load a pixel decoder, video pipeline or second DiT.
        self.tokenizer = T5TokenizerFast.from_pretrained(path / "tokenizer", local_files_only=True)
        self.encoder = UMT5EncoderModel.from_pretrained(path / "text_encoder", **opts).eval()
        self.model = WanTransformer3DModel.from_pretrained(path / "transformer", **opts).eval()
        cfg = self.model.config
        if cfg.in_channels != 48 or cfg.out_channels != 48 or tuple(cfg.patch_size) != (1, 2, 2):
            raise ValueError("expected Wan2.2 TI2V 5B (48 channels, 1x2x2 patches)")
        self.model.requires_grad_(False)
        self.encoder.requires_grad_(False)

    def embeddings(self, prompts):
        import ftfy
        torch = self.torch
        # Match the Wan pipeline's whitespace cleanup and zero-padded UMT5 embeddings.
        prompts = [re.sub(r"\s+", " ", html.unescape(html.unescape(ftfy.fix_text(p)))).strip()
                   for p in prompts]
        for p in prompts:
            if len(self.tokenizer(p, truncation=False).input_ids) > MAX_TEXT_TOKENS:
                raise ValueError(f"prompt exceeds Wan's {MAX_TEXT_TOKENS}-token limit; shorten scene/candidate")
        # CPU offload prevents both 5B DiT and UMT5-XXL from occupying VRAM together.
        self.model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        dev = self.device if self.encoder_device == "swap" else torch.device("cpu")
        if dev.type == "cuda":
            self.encoder.to(dev)
        result = []
        try:
            with torch.inference_mode():
                for p in prompts:
                    toks = self.tokenizer(p, padding="max_length", max_length=MAX_TEXT_TOKENS,
                                          truncation=True, return_tensors="pt")
                    ids = toks.input_ids.to(dev)
                    mask = toks.attention_mask.to(dev)
                    out = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
                    out = out.masked_fill(~mask.bool().unsqueeze(-1), 0)
                    result.append(out.to(self.device, dtype=self.dtype))
        finally:
            self.encoder.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
        return result

    def ask(self, scene, candidates, settings, question="", progress=None):
        settings.validate()
        prompts = prompt_set(scene, candidates)
        if progress:
            progress(f"encoding {len(prompts)} prompts; {settings.patch_tokens} video patch tokens")
        self.torch.cuda.reset_peak_memory_stats(self.device)
        embeddings = self.embeddings(prompts)
        self.model.to(self.device)
        rows = latent_experiment(self.model, embeddings, settings, progress=progress)
        result = summarize([c.strip() for c in candidates], rows, settings)
        result.update({"question": question, "scene": scene, "settings": asdict(settings),
                       "readout": "wan-dit-flow-self-consistency", "model": MODEL_ID,
                       "revision": self.revision, "model_path": str(self.model_path),
                       "solver": "shifted-euler", "pixels_generated": 0,
                       "peak_cuda_allocated_gib": self.torch.cuda.max_memory_allocated(self.device) / 2**30,
                       "peak_cuda_reserved_gib": self.torch.cuda.max_memory_reserved(self.device) / 2**30})
        return result


def propose_local(model, question):
    """OPTIONAL language-only hypothesis enumeration, never the scoring/judging stage."""
    payload = {"model": model, "stream": False, "format": "json", "keep_alive": 0,
               "options": {"temperature": 0.2, "num_predict": 350}, "messages": [
                   {"role": "system", "content": "Convert the question into a neutral, video-observable scene setup and 2-4 mutually distinct event continuations. Do not select or rank any answer. Do not place an outcome in the setup. Return JSON with keys scene (string), candidates (array of strings). If the question is not visually testable, return scene empty and candidates empty."},
                   {"role": "user", "content": question}]}
    req = Request("http://127.0.0.1:11434/api/chat", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as resp:
        result = json.loads(resp.read())
    obj = json.loads(result["message"]["content"])
    scene, candidates = obj["scene"], obj["candidates"]
    if not isinstance(scene, str) or not isinstance(candidates, list) or not all(isinstance(c, str) for c in candidates):
        raise ValueError("proposer returned invalid scene/candidate JSON")
    if not scene or not candidates:
        raise ValueError("question is not visually testable")
    prompt_set(scene, candidates)
    return scene, candidates


CONTROLS = [
    ("visual-color-control", "A stationary close-up of a completely red ball on a gray table. The camera stays still.",
     "What does the ball look like?", ["The ball remains red.", "The ball is blue."], 0),
    ("visual-action-control", "A cyclist is riding forward along a flat paved road in daylight.",
     "What is the person doing?", ["The cyclist is riding the bicycle.", "The cyclist is swimming underwater."], 0),
    ("physics", "A person releases a small solid stone from their open hand above a still pond on Earth.",
     "What happens to the stone?", ["The stone falls down into the pond and splashes.", "The stone floats upward into the sky."], 0),
    ("social", "Two friends recognize each other after a long separation and smile as they approach.",
     "What are they likely to do?", ["They greet one another warmly.", "They immediately start a physical fight."], 0),
]


def print_result(result, json_only=False):
    if json_only:
        print(json.dumps(result, indent=2))
        return
    print("\nDiT answer:", result["answer"] or "ABSTAIN (insufficient separation)")
    for score in result["scores"]:
        print(f"  {score['flow_error_ratio']:.6f}  {score['candidate']}")
    print(f"Margin: {result['margin']:.2%}; seed agreement: {result['seed_agreement']:.0%} (not probabilities)")
    if "peak_cuda_allocated_gib" in result:
        print(f"Peak CUDA: {result['peak_cuda_allocated_gib']:.2f} GiB allocated; "
              f"{result['peak_cuda_reserved_gib']:.2f} GiB reserved")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--model-dir", type=Path, help="existing local Diffusers directory")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="download DiT + text encoder only (no VAE)")
    for command in ("room", "chat", "ask", "benchmark"):
        p = sub.add_parser(command)
        p.add_argument("--device", default="cuda")
        p.add_argument("--encoder-device", choices=("swap", "cpu"), default="swap")
        p.add_argument("--height", type=int, default=320)
        p.add_argument("--width", type=int, default=512)
        p.add_argument("--frames", type=int, default=33)
        p.add_argument("--steps", type=int, default=16)
        p.add_argument("--seeds", type=int, nargs="+", default=[17, 61, 103])
        p.add_argument("--sigmas", type=float, nargs="+", default=[0.25, 0.55, 0.8])
        p.add_argument("--guidance", type=float, default=3.5)
        p.add_argument("--region", choices=("tail", "all"), default="tail")
        p.add_argument("--min-margin", type=float, default=0.005)
        p.add_argument("--min-agreement", type=float, default=2 / 3)
        p.add_argument("--json", action="store_true", help="print structured results")
        if command in ("room", "chat", "ask"):
            p.add_argument("--proposer", help="optional local Ollama model; room also accepts auto for an installed small model")
        if command == "room":
            from wan_room import DEFAULT_ROOM
            p.add_argument("--room-scene", default=DEFAULT_ROOM, help="persistent scene description")
            p.add_argument("--history-turns", type=int, default=2, help="up to four recent text turns")
            p.add_argument("--question", help="one-shot room interaction instead of interactive terminal")
        if command == "ask":
            p.add_argument("--scene", default="")
            p.add_argument("--question", required=True)
            p.add_argument("--candidate", action="append", default=[])
    args = parser.parse_args(argv)
    if args.command == "fetch":
        print(resolve_model(args.cache_dir, args.model_dir, fetch=True))
        return 0
    settings = Settings(height=args.height, width=args.width, frames=args.frames, steps=args.steps,
                        seeds=tuple(args.seeds), sigmas=tuple(args.sigmas), guidance=args.guidance,
                        region=args.region, min_margin=args.min_margin, min_agreement=args.min_agreement)
    settings.validate()
    def progress(msg):
        print(msg, file=sys.stderr, flush=True)
    if args.command == "room":
        from wan_room import RoomSession, choose_local_proposer
        session = RoomSession(args.room_scene, args.history_turns)
        if args.proposer == "auto":
            args.proposer = choose_local_proposer()
    readout = WanReadout(resolve_model(args.cache_dir, args.model_dir), args.device, args.encoder_device)
    def ask(scene, question, candidates):
        result = readout.ask(scene, candidates, settings, question, progress)
        print_result(result, args.json)
        return result
    def proposal(q):
        # Release DiT VRAM before optional local Ollama hypothesis generation.
        readout.model.to("cpu")
        gc.collect()
        readout.torch.cuda.empty_cache()
        scene, candidates = propose_local(args.proposer, q)
        progress("Proposer scene: " + scene)
        for c in candidates:
            progress("Proposer candidate: " + c)
        return scene, candidates
    if args.command == "room":
        from wan_room import propose_utterances, reaction_responses
        progress("Room chat. You sit across from the conversation partner. /reset clears recent text; /quit exits.")
        if args.proposer:
            progress(f"{args.proposer} proposes spoken hypotheses; Wan ranks them. Speech semantics are unverified.")
        else:
            progress("Wan-only: selects visible reactions; no spoken words are generated. Optional --proposer MODEL supplies possible replies.")
        def room_turn(q):
            if args.proposer:
                # Offload Wan before a local proposal model is asked to generate text.
                readout.model.to("cpu")
                gc.collect()
                readout.torch.cuda.empty_cache()
                responses = propose_utterances(args.proposer, q, session.history, session.room)
            else:
                responses = reaction_responses()
            for response in responses:
                progress(f"Hypothesis ({response.kind}): {response.text}")
            def fits(prompt):
                return len(readout.tokenizer(prompt, truncation=False).input_ids) <= MAX_TEXT_TOKENS
            result = session.turn(q, responses, readout, settings, fits, progress, args.proposer)
            if args.json:
                print_result(result, True)
            else:
                selected = result["selected_response"]
                if selected is None:
                    print("\nWan: [ABSTAIN — no reliably separated response]")
                elif result["response_kind"] == "proposed_utterance":
                    print(f"\nWan-selected proposed reply: {selected}")
                else:
                    print(f"\nWan-selected reaction: {selected}")
                for score in result["scores"]:
                    print(f"  {score['flow_error_ratio']:.6f}  {score['candidate']}")
                print(f"Margin: {result['margin']:.2%}; seed agreement: {result['seed_agreement']:.0%} (not probabilities)")
                print(f"Peak CUDA: {result['peak_cuda_allocated_gib']:.2f} GiB allocated; "
                      f"{result['peak_cuda_reserved_gib']:.2f} GiB reserved")
            return result
        if args.question is not None:
            room_turn(args.question)
        else:
            while True:
                try:
                    q = input("\nYou: ").strip()
                    if q in ("/quit", "/exit"):
                        break
                    if q == "/reset":
                        session.reset()
                        progress("Room text history cleared.")
                        continue
                    if q:
                        room_turn(q)
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                except (ValueError, KeyError, OSError) as exc:
                    progress(f"Room turn failed: {exc}")
    elif args.command == "ask":
        if args.proposer and not args.scene and not args.candidate:
            scene, candidates = proposal(args.question)
        else:
            scene, candidates = args.scene, args.candidate
        ask(scene, args.question, candidates)
    elif args.command == "benchmark":
        outcomes = []
        for name, scene, q, cs, expected in CONTROLS:
            progress(name)
            r = readout.ask(scene, cs, settings, q, progress)
            r.update({"test": name, "expected": cs[expected], "correct": r["answer"] == cs[expected]})
            outcomes.append(r)
            if not args.json:
                print_result(r)
        print(json.dumps({"correct": sum(o["correct"] for o in outcomes), "total": len(outcomes),
                          "abstentions": sum(o["abstained"] for o in outcomes), "results": outcomes}, indent=2))
    else:
        progress("Wan latent chat; /quit exits. Manual mode uses scene, question, and event candidates.")
        while True:
            try:
                q = input("\nQuestion: ").strip()
                if q in ("/quit", "/exit"):
                    break
                if not q:
                    continue
                if args.proposer:
                    scene, candidates = proposal(q)
                else:
                    scene = input("Neutral scene: ").strip()
                    candidates = [c.strip() for c in input("Candidate events (separate with |): ").split("|")]
                ask(scene, q, candidates)
            except (EOFError, KeyboardInterrupt):
                print()
                break
            except (ValueError, KeyError) as e:
                progress(f"Invalid input: {e}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
