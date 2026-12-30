#!/usr/bin/env python3
"""Text-only access to the shared, video-trained VILA-U transformer."""
import argparse
import hashlib
import json
import math
import os
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = "mit-han-lab/vila-u-7b-256"
REVISION = "91f97e4b4746e6c2a27a168726ff5a2b9fe0d850"
SHA256 = {
    "model-00001-of-00003.safetensors": "6a98355c89469097791d183eee4b6645bacd23f6dd4812cd5fe07616bc646070",
    "model-00002-of-00003.safetensors": "f34b04257f386fb9785382ec5bc28bdc3db9e54514ceb590ac7d22226471b459",
    "model-00003-of-00003.safetensors": "7b124fff2cb7b2d696f7fc99b25404d1bfd82b72b408b6f1a4f707214a9dc283",
    "tokenizer.model": "7aedb3582ecda9fa99ee9242c17a9658f6744db083ee6ebdc8fb14857f84d220",
}
ROOT = Path(os.environ.get("VILA_U_DIR", ".models/vila-u-7b-256/llm"))
SYSTEM = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions."
)
VISUAL = ("<im_start>", "<im_end>", "<vi_start>", "<vi_end>", "<image>", "<video>")
CONTROL = VISUAL + ("<s>", "</s>", "<unk>")
MODEL_ID = "vila-u-7b-256-text"
MAX_BODY = 128 * 1024
MAX_CONTEXT = 8192


def clean(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text must be a non-empty string.")
    if any(marker in text for marker in CONTROL):
        raise ValueError("Media and reserved tokenizer markers are disabled in text mode.")
    return text.strip()


def validate_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must contain at least one user message")
    system = SYSTEM
    if isinstance(messages[0], dict) and messages[0].get("role") == "system":
        system = clean(messages[0].get("content"))
        messages = messages[1:]
    turns = []
    for i, msg in enumerate(messages):
        expected = "user" if i % 2 == 0 else "assistant"
        if not isinstance(msg, dict) or msg.get("role") != expected:
            raise ValueError("Messages must alternate user/assistant, ending with user.")
        turns.append((expected, clean(msg.get("content"))))
    if not turns or turns[-1][0] != "user":
        raise ValueError("Conversation must end with user.")
    return system, turns


def render(system, turns):
    # Matches upstream vila_u/conversation.py conv_vicuna_v1 exactly.
    out = system + " "
    for role, content in turns:
        if role == "user":
            out += "USER: " + content + " "
        else:
            out += "ASSISTANT: " + content + "</s>"
    return out + "ASSISTANT:"


def fit_prompt(token_count, system, turns, context, reserve):
    if reserve < 1 or reserve >= context:
        raise ValueError("max_new_tokens must be positive and smaller than context.")
    trimmed = list(turns)
    while True:
        prompt = render(system, trimmed)
        n = token_count(prompt)
        if n + reserve <= context:
            return prompt, n, len(turns) - len(trimmed)
        if len(trimmed) <= 1:
            raise ValueError(f"Latest prompt is too long ({n} tokens; budget {context-reserve}).")
        trimmed = trimmed[2:]


def read_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def header(path):
    # Parse safetensors metadata, not weights. Reject malformed/truncated files.
    with path.open("rb") as f:
        size = path.stat().st_size
        n_bytes = f.read(8)
        if len(n_bytes) != 8:
            raise ValueError(f"Short safetensors header: {path}")
        n = struct.unpack("<Q", n_bytes)[0]
        if n > 100_000_000 or n > size - 8:
            raise ValueError(f"Invalid safetensors header: {path}")
        data = json.loads(f.read(n))
    tensors = {k: v for k, v in data.items() if k != "__metadata__"}
    offsets = sorted(v["data_offsets"] for v in tensors.values())
    prev = 0
    for start, stop in offsets:
        if start != prev or stop < start:
            raise ValueError(f"Invalid/overlapping data offsets: {path}")
        prev = stop
    if prev + n + 8 != size:
        raise ValueError(f"Truncated or oversized safetensors: {path}")
    return tensors


def audit(path, metadata_only=False, verify_hashes=False):
    if metadata_only and verify_hashes:
        raise ValueError("Cannot verify full hashes with --metadata-only.")
    cfg = read_json(path / "config.json")
    index = read_json(path / "model.safetensors.index.json")
    if cfg.get("model_type") != "llama" or cfg.get("architectures") != ["LlamaForCausalLM"]:
        raise ValueError("Expected standalone LlamaForCausalLM language core.")
    if (cfg["hidden_size"], cfg["num_hidden_layers"], cfg["vocab_size"]) != (4096, 32, 32004):
        raise ValueError("Architecture differs from released VILA-U 7B.")
    tokens = read_json(path / "added_tokens.json")
    if tokens != dict(zip(VISUAL[:4], range(32000, 32004))):
        raise ValueError("Unexpected VILA-U visual token IDs.")
    wm = index["weight_map"]
    expected = {"lm_head.weight", "model.embed_tokens.weight", "model.norm.weight"}
    for i in range(32):
        expected.update(f"model.layers.{i}.{s}.weight" for s in (
            "input_layernorm", "post_attention_layernorm", "mlp.down_proj",
            "mlp.gate_proj", "mlp.up_proj", "self_attn.q_proj",
            "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"))
    if set(wm) != expected:
        raise ValueError("Tensor index is not the expected complete language core.")
    shards = sorted(set(wm.values()))
    if len(shards) != 3 or any(Path(x).name != x or not x.endswith(".safetensors") for x in shards):
        raise ValueError("Unexpected shard layout")
    file_bytes = 0
    if not metadata_only:
        for shard in shards:
            h = header(path / shard)
            if set(h) != {k for k, v in wm.items() if v == shard}:
                raise ValueError(f"Index/header mismatch: {shard}")
            for name, spec in h.items():
                if spec["dtype"] != "BF16":
                    raise ValueError(f"Unexpected checkpoint dtype: {name}")
                a, b = spec["data_offsets"]
                if b-a != math.prod(spec["shape"])*2:
                    raise ValueError(f"Tensor shape/size mismatch: {name}")
                if name in ("lm_head.weight", "model.embed_tokens.weight") and spec["shape"] != [32004, 4096]:
                    raise ValueError(f"Wrong vocabulary matrix shape: {name}")
                file_bytes += b-a
        if file_bytes != index["metadata"]["total_size"]:
            raise ValueError("Tensor byte count mismatch.")
    if verify_hashes:
        for name, expected_hash in SHA256.items():
            digest = hashlib.sha256()
            with (path / name).open("rb") as f:
                for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != expected_hash:
                raise ValueError(f"SHA256 mismatch: {name}")
    return {
        "source": REPO, "revision": REVISION,
        "parameter_count_from_index": index["metadata"]["total_size"] // 2,
        "tensor_count": len(expected), "shards": shards,
        "weight_gib_bf16": index["metadata"]["total_size"] / 2**30,
        "verified_shard_headers": not metadata_only,
        "verified_weight_sha256": verify_hashes,
        "vision_modules_loaded": 0,
    }


def fetch(path):
    from huggingface_hub import snapshot_download
    if path.name != "llm":
        raise ValueError("fetch destination must end in /llm")
    snapshot_download(repo_id=REPO, revision=REVISION, local_dir=str(path.parent),
                      allow_patterns=["llm/*"], max_workers=3)
    print(json.dumps(audit(path, verify_hashes=True), indent=2))


class HFCore:
    def __init__(self, path, device, context, dtype="auto", validate=True):
        import torch
        from transformers import LlamaForCausalLM, LlamaTokenizer

        self.torch = torch
        self.context = context
        self.device = torch.device(device)
        if context < 128 or context > MAX_CONTEXT:
            raise ValueError(f"Context must be between 128 and {MAX_CONTEXT}.")
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Device must be cpu, cuda, or cuda:N.")
        if validate:
            audit(path)
        elif not (path / "config.json").exists():
            raise ValueError("Local model directory is missing.")
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable. Install CUDA PyTorch; use --device cpu only with sufficient RAM.")
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
            default_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            default_dtype = torch.float32
        torch_dtype = {"auto": default_dtype, "fp32": torch.float32,
                       "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]
        if self.device.type == "cpu" and dtype == "fp16":
            raise ValueError("Use fp32 or bf16 on CPU.")
        cfg = read_json(path / "config.json")
        # Guard target CPU and low-memory GPU before allocating. Exact for the
        # released checkpoint; smoke-test override still uses conservative floor.
        index_file = path / "model.safetensors.index.json"
        if index_file.exists():
            weight_bytes = read_json(index_file)["metadata"]["total_size"]
            weight_bytes *= torch.tensor([], dtype=torch_dtype).element_size() / 2
            kv_bytes = (2 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"]
                        * (cfg["hidden_size"] // cfg["num_attention_heads"])
                        * torch.tensor([], dtype=torch_dtype).element_size() * context)
            needed = weight_bytes + kv_bytes + 1.5 * 2**30
            if self.device.type == "cuda":
                available = torch.cuda.mem_get_info(self.device)[0]
            else:
                available = next(int(line.split()[1]) * 1024 for line in
                                 Path("/proc/meminfo").read_text().splitlines()
                                 if line.startswith("MemAvailable:"))
            if available < needed:
                raise RuntimeError(f"Estimated requirement {needed/2**30:.1f} GiB exceeds available {available/2**30:.1f} GiB; reduce context or use a quantized GGUF.")
        self.tokenizer = LlamaTokenizer.from_pretrained(
            str(path), local_files_only=True, legacy=False)
        self.model, info = LlamaForCausalLM.from_pretrained(
            str(path), local_files_only=True, use_safetensors=True,
            torch_dtype=torch_dtype, low_cpu_mem_usage=True, device_map={"": str(self.device)},
            attn_implementation="sdpa", output_loading_info=True,
        )
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Checkpoint loading mismatch: {info}")
        self.model.eval()
        self.tokenizer.model_max_length = context
        self.ban = [i for i in self.tokenizer.all_special_ids if i != self.tokenizer.eos_token_id]
        if validate and self.tokenizer.convert_tokens_to_ids(list(VISUAL[:4])) != list(range(32000, 32004)):
            raise RuntimeError("Tokenizer does not match VILA-U.")
        if self.device.type == "cuda":
            print(f"CUDA allocated {torch.cuda.memory_allocated(self.device)/2**30:.2f} GiB", file=sys.stderr)
        print(f"Loaded {sum(p.numel() for p in self.model.parameters()):,} parameters; dtype={torch_dtype}; context={context}; vision modules=0",
              file=sys.stderr)

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=True)

    def count(self, text):
        return len(self.ids(text))

    def generate(self, prompt, max_new_tokens, temperature, top_p, seed):
        torch = self.torch
        input_ids = self.ids(prompt)
        n = len(input_ids)
        max_new_tokens = completion_budget(self.context, n, max_new_tokens)
        if seed is not None:
            torch.manual_seed(seed)
        x = torch.tensor([input_ids], device=self.device)
        kw = dict(max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                  eos_token_id=self.tokenizer.eos_token_id,
                  pad_token_id=self.tokenizer.pad_token_id,
                  use_cache=True, suppress_tokens=self.ban,
                  return_dict_in_generate=False)
        if temperature > 0:
            kw.update(temperature=temperature, top_p=top_p, top_k=0)
        else:
            # Remove the checkpoint's sampling defaults in greedy mode.
            kw.update(temperature=1.0, top_p=1.0, top_k=50)
        start = time.monotonic()
        with torch.inference_mode():
            output = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x), **kw)
        new = output[0, n:].tolist()
        result = self.tokenizer.decode(new, skip_special_tokens=True).strip()
        elapsed = time.monotonic() - start
        return {"text": result, "prompt_tokens": n, "completion_tokens": len(new),
                "finish_reason": "stop" if self.tokenizer.eos_token_id in new else "length",
                "seconds": elapsed}

    def score(self, prompt, candidate):
        # Teacher-force candidate text on the same core, without another LLM.
        base = self.ids(prompt)
        full = self.ids(prompt + " " + clean(candidate))
        if full[:len(base)] != base or len(full) <= len(base):
            raise ValueError("Candidate merges with the prompt token boundary.")
        if len(full) > self.context:
            raise ValueError("Candidate exceeds context.")
        x = self.torch.tensor([full], device=self.device)
        with self.torch.inference_mode():
            logits = self.model(input_ids=x, use_cache=False).logits[0, len(base)-1:-1]
            lp = logits.float().log_softmax(-1).gather(-1, x[0, len(base):, None]).sum().item()
        n = len(full) - len(base)
        return {"candidate": candidate, "tokens": n, "sum_logprob": lp,
                "mean_logprob": lp/n}


def completion_budget(context, prompt_tokens, max_tokens=None):
    remaining = context - prompt_tokens
    if remaining < 1:
        raise ValueError("Prompt leaves no room for completion tokens.")
    if max_tokens is None:
        return remaining
    if not 1 <= max_tokens <= remaining:
        raise ValueError("Prompt exceeds context budget.")
    return max_tokens


def generation_options(max_tokens, temperature, top_p, seed):
    if max_tokens is not None and (type(max_tokens) is not int or not 1 <= max_tokens < MAX_CONTEXT):
        raise ValueError(f"max_tokens must be null (automatic) or an integer in [1, {MAX_CONTEXT-1}].")
    if type(temperature) not in (int, float) or not math.isfinite(temperature) or not 0 <= temperature <= 2:
        raise ValueError("temperature must be in [0, 2].")
    if type(top_p) not in (int, float) or not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1].")
    if seed is not None and (type(seed) is not int or not 0 <= seed <= 2**32-1):
        raise ValueError("seed must be an integer in [0, 2^32-1].")
    return max_tokens, temperature, top_p, seed


def chat_once(core, messages, max_tokens=None, temperature=0.7, top_p=0.9, seed=None):
    max_tokens, temperature, top_p, seed = generation_options(max_tokens, temperature, top_p, seed)
    system, turns = validate_messages(messages)
    # Keep history whenever possible. With no explicit cap, fill the remaining
    # context after the formatted prompt, leaving at least one output token.
    reserve = 1 if max_tokens is None else max_tokens
    prompt, n, dropped = fit_prompt(core.count, system, turns, core.context, reserve)
    budget = completion_budget(core.context, n, max_tokens)
    out = core.generate(prompt, budget, temperature, top_p, seed)
    out["discarded_messages"] = dropped
    return out


def repl(core, args):
    history = []
    print("VILA-U shared transformer; text-only. /reset, /exit", file=sys.stderr)
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q in ("/exit", "/quit"):
            break
        if q == "/reset":
            history.clear()
            print("History cleared.")
            continue
        if not q:
            continue
        msgs = history + [{"role": "user", "content": q}]
        try:
            out = chat_once(core, msgs, args.max_new_tokens, args.temperature, args.top_p, args.seed)
        except (ValueError, RuntimeError) as e:
            print(f"Error: {e}", file=sys.stderr)
            continue
        print("VILA-U:", out["text"] or "[no text]")
        print(f'{out["completion_tokens"]} tokens / {out["seconds"]:.2f}s; dropped {out["discarded_messages"]} messages',
              file=sys.stderr)
        if out["text"]:
            # Generated reserved markers are suppressed; do not insert unsafe
            # control text into the next prompt if the model spells one out.
            try:
                clean(out["text"])
            except ValueError:
                continue
            history = msgs[out["discarded_messages"]:] + [{"role": "assistant", "content": out["text"]}]


def serve(core, port):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, data):
            body = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/v1/models":
                return self.reply(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}]})
            if self.path == "/health":
                return self.reply(200, {"status": "ok", "model": MODEL_ID, "vision_modules": 0})
            self.reply(404, {"error": {"message": "Not found"}})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.reply(404, {"error": {"message": "Not found"}})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= MAX_BODY:
                    raise ValueError("Body too large or empty.")
                req = json.loads(self.rfile.read(n))
                if not isinstance(req, dict):
                    raise ValueError("Expected JSON object.")
                if req.get("stream") or req.get("n", 1) != 1 or req.get("tools") or req.get("tool_choice"):
                    raise ValueError("Only one non-streaming, text-only completion is supported.")
                if req.get("model", MODEL_ID) != MODEL_ID:
                    raise ValueError("Unknown model.")
                # Fail busy rather than accumulating multiple GPU requests.
                if not lock.acquire(blocking=False):
                    return self.reply(429, {"error": {"message": "Model busy"}})
                try:
                    out = chat_once(core, req.get("messages"), req.get("max_tokens"),
                                    req.get("temperature", 0.7), req.get("top_p", 0.9), req.get("seed"))
                finally:
                    lock.release()
                self.reply(200, {
                    "id": f"chatcmpl-{time.time_ns()}", "object": "chat.completion",
                    "created": int(time.time()), "model": MODEL_ID,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": out["text"]},
                                 "finish_reason": out["finish_reason"]}],
                    "usage": {"prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"],
                              "total_tokens": out["prompt_tokens"] + out["completion_tokens"]},
                    "discarded_messages": out["discarded_messages"],
                })
            except (ValueError, TypeError, UnicodeError) as e:
                self.reply(400, {"error": {"message": str(e)}})
            except RuntimeError as e:
                print(e, file=sys.stderr)
                self.reply(500, {"error": {"message": "Inference failed; see server log."}})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Listening on http://127.0.0.1:{port}/v1", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, default=ROOT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--context", type=int, default=MAX_CONTEXT,
                   help="Total prompt + completion context (default: %(default)s).")
    p.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    # Explicit dev-only option prevents a toy checkpoint from masquerading as VILA-U.
    p.add_argument("--allow-other-llama", action="store_true", help=argparse.SUPPRESS)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="Download only the pinned llm/ subfolder.")
    inspect = sub.add_parser("inspect", help="Check language checkpoint index and safetensors headers.")
    inspect.add_argument("--metadata-only", action="store_true")
    inspect.add_argument("--hash", action="store_true", help="Verify original weight and tokenizer SHA256 digests.")
    for mode in ("chat", "ask", "complete"):
        c = sub.add_parser(mode, help={"chat": "Interactive chat", "ask": "Single question",
                                       "complete": "Raw text continuation (no conversation template)"}[mode])
        if mode != "chat":
            c.add_argument("text")
        c.add_argument("--max-new-tokens", type=int,
                       help="Explicit output cap; default uses all remaining context.")
        c.add_argument("--temperature", type=float, default=0.7)
        c.add_argument("--top-p", type=float, default=0.9)
        c.add_argument("--seed", type=int)
    probe = sub.add_parser("probe", help="Compare candidate answer log-likelihoods.")
    probe.add_argument("question")
    probe.add_argument("candidate", nargs="+")
    api = sub.add_parser("serve", help="Local non-streaming OpenAI-compatible chat endpoint.")
    api.add_argument("--port", type=int, default=8765)
    args = p.parse_args(argv)
    try:
        if args.command == "fetch":
            fetch(args.model_dir)
            return
        if args.command == "inspect":
            print(json.dumps(audit(args.model_dir, args.metadata_only, args.hash), indent=2))
            return
        if args.allow_other_llama:
            print("DEVELOPMENT MODEL OVERRIDE: not verified VILA-U weights", file=sys.stderr)
        core = HFCore(args.model_dir, args.device, args.context, args.dtype, not args.allow_other_llama)
        if args.command == "chat":
            repl(core, args)
        elif args.command in ("ask", "complete"):
            opts = generation_options(args.max_new_tokens, args.temperature, args.top_p, args.seed)
            if args.command == "ask":
                out = chat_once(core, [{"role": "user", "content": args.text}], *opts)
            else:
                out = core.generate(clean(args.text), *opts)
            print(out["text"])
            print(json.dumps({k: v for k, v in out.items() if k != "text"}), file=sys.stderr)
        elif args.command == "probe":
            if len(args.candidate) < 2:
                raise ValueError("Provide at least two candidates.")
            prompt = render(SYSTEM, [("user", clean(args.question))])
            rows = [core.score(prompt, x) for x in args.candidate]
            print(json.dumps(sorted(rows, key=lambda x: x["mean_logprob"], reverse=True), indent=2))
        elif args.command == "serve":
            serve(core, args.port)
    except (ValueError, RuntimeError, OSError, ImportError, KeyError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
