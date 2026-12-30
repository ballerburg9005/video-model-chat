# video-model-chat

Text-only bridges into the **actual neural networks of released video generation models**, not an external chatbot describing videos.

- **VILA-U**: native video-trained language transformer and text output head (below).
- **Wan2.2 TI2V 5B**: experimental direct DiT latent readout, no VAE or pixels. [Wan installation, chat, algorithm and controls](WAN_DIT.md).

## Selected checkpoint

[MIT HAN Lab VILA-U 7B 256](https://huggingface.co/mit-han-lab/vila-u-7b-256), pinned to revision `91f97e4b4746e6c2a27a168726ff5a2b9fe0d850`. [Paper](https://arxiv.org/abs/2409.04429) · [Upstream implementation](https://github.com/mit-han-lab/vila-u/tree/4ea42ead2ce22b035ee74c7966eed245bca3e927).

VILA-U uses a shared autoregressive language transformer for video/image synthesis and visual/language understanding. In the released code, `VILAUMetaForCausalLM.generate_video_content()` adds the video-start token, then calls `self.generate()`, which invokes `self.llm.generate()` with the visual prediction components. Its default conversation formatting is Vicuna v1. The released checkpoint includes a conventional `llm/` directory, with all 32 Llama decoder layers and the text output head.

This project loads **that directory, not the original Vicuna/Llama base model**. It uses standard `LlamaForCausalLM` with the language head, avoiding the patched visual prediction code entirely.

```text
Text -> original VILA-U tokenizer
     -> VILA-U shared transformer (all 32 layers)
     -> original VILA-U language head
     -> text token sampling -> text

Excluded: visual tokens / RQTransformer / vision tower /
          multimodal projector / RQVAE decoder / pixels
```

Sources: [video and text inference upstream](https://github.com/mit-han-lab/vila-u/blob/4ea42ead2ce22b035ee74c7966eed245bca3e927/vila_u/model/vila_u_arch.py#L594), [conversation template](https://github.com/mit-han-lab/vila-u/blob/4ea42ead2ce22b035ee74c7966eed245bca3e927/vila_u/conversation.py#L106), [released language weights](https://huggingface.co/mit-han-lab/vila-u-7b-256/tree/91f97e4b4746e6c2a27a168726ff5a2b9fe0d850/llm).

This is not a claim that the model has an inner monologue, that it is simulating a video during text-only inference, or that its answers necessarily exhibit superior physical/social understanding. The original LLM priors, vision-language training and video training cannot be disentangled by a single conversation. VILA-U generates short, low-resolution frame sequences, not modern high-fidelity video. Ordinary diffusion models (e.g. Wan or HunyuanVideo) are a different case: their denoisers have no native text output head. A text encoder alone is not the denoiser. The VILA-U bridge selects a model whose native language head solves that interface problem. The [separate Wan experiment](WAN_DIT.md) instead ranks text hypotheses with the denoiser itself.

## Run on your RTX 3090 (Linux)

Python 3.10–3.12, an NVIDIA driver supporting the CUDA 12.4 PyTorch wheel, about 16 GB free disk space, and one 24 GB 3090. No video framework or external API.

```bash
git clone https://github.com/ballerburg9005/video-model-chat.git
cd video-model-chat

python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# Only the model's llm/ files (~13.48 GB); no visual weights.
python bridge.py fetch

# Inspect indexes and every safetensors header without loading tensors.
python bridge.py inspect --hash

# Interactive text directly to the video-trained checkpoint.
python bridge.py chat
```

This does not use a chat model as a translator. No remote inference, system-level installation, monkey patching, or video output. After fetching, runtime loads local safetensors with no remote code. `VILA_U_DIR` or `--model-dir /path/to/llm` selects an already downloaded local directory. All global flags precede the subcommand.

Terminal commands: `/reset` clears the conversation; `/exit` exits. The default total context is 8,192 tokens. `chat`, `ask`, and `complete` use all remaining tokens after the actual tokenized prompt (including chat history and template), unless `--max-new-tokens` specifies a smaller cap. Generation still stops at EOS. Older complete message pairs are dropped when needed to fit the requested output budget (at least one token in automatic mode); the latest message is never silently truncated.

```bash
# One-shot deterministic answer:
python bridge.py ask "A person comes home drenched and sets a closed umbrella by the door. What can we infer?" --temperature 0 --max-new-tokens 128

# No system prompt, conversation template, or assistant relay:
python bridge.py complete "The glass slipped from the table and" --temperature 0

# Reduce context/output cap if needed:
python bridge.py --context 4096 chat --max-new-tokens 256

# Compare model-native conditional token log-likelihoods:
python bridge.py probe "A person reaches for a cup, but another person already holds it. What is likely to happen?" "They may ask for the cup." "They immediately teleport outside."
```

Probe ranks by mean conditional log-probability per token; it also reports total log-probability and candidate token count. This is a relative language preference, not calibrated truth or evidence that video training caused a particular behavior.

### Local API

```bash
python bridge.py serve --port 8765
```

```bash
curl -s http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"vila-u-7b-256-text","messages":[{"role":"user","content":"Why might a person avoid eye contact?"}],"temperature":0}'
```

Omit `max_tokens` (or set it to `null`) to use the remaining context. An explicit positive integer is supported up to 8,191, provided the formatted prompt and requested completion fit the configured context.

Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`. Model stays resident; one request at a time; JSON text only; non-streaming; no tools, image input, or audio/video. Binds exclusively to loopback; no authentication is supplied. Not intended for public exposure.

## Memory budget

The checkpoint index reports 6,738,448,384 language parameters (12.55 GiB of BF16 weights), 32 layers, 32 KV heads, width 4096, vocab 32004. The KV cache alone costs 0.5 MiB/token at BF16 for batch size 1.

| Context | Weights + KV | Estimated total including runtime/activations |
|---:|---:|---:|
| 2,048 | 13.55 GiB | ~15–18 GiB |
| 4,096 | 14.55 GiB | ~16–20 GiB |
| 8,192 | 16.55 GiB | ~19–23+ GiB |

These are arithmetic estimates, **not measured 3090 performance**. Defaults: native BF16 (FP16 fallback), 8,192 context, one sequence, no visual modules. `--dtype fp16` is available. If GPU memory is already occupied, release it or use `--context 2048` (or `--context 1024`). CPU fp32 needs more than 27 GiB available and much more time. The bridge checks approximate free memory before loading the indexed checkpoint and fails rather than falling back to CPU silently.

## Validation

```bash
python -m unittest -v
```

The standard-library tests exercise actual prompt format, context window management, text-only enforcement, generation argument validation, tensor-index checks and truncation detection. `inspect --metadata-only` validates the official config/index before downloading the large shards; regular `inspect` additionally checks every shard header and byte range. The pinned fetch and optional `inspect --hash` also verify SHA256 digests of all three original weights shards and the tokenizer model against the Hub revision metadata. Without `--hash`, checks are structural only.

The separate `smoke_tiny.py` runs real Transformers load/generate/score on a small **random** Llama with the official VILA-U tokenizer to test the bridge plumbing on CPUs. It is not a semantic evaluation and never claims the randomly initialized weights are VILA-U.

## Source and licenses

Bridge code is MIT. Model weights stay at Hugging Face; upstream model card identifies the checkpoint as MIT. Respect any upstream model and dataset restrictions. No weights, tokens, credentials, or server configuration are committed.

### Optional constrained CPU smoke test

With Ollama installed (0.6.4 or newer with safetensors import and Q2_K support), `bash smoke_ollama.sh` converts the exact local `llm/` checkpoint to a Q2_K GGUF and performs one short raw-prompt completion. For the older Ollama importer, it stages an equivalent object-form special-token map without modifying the original weights or tokenizer IDs. It starts and stops its **own** loopback-only Ollama process at port 18765 and uses `.smoke/models`, not your usual Ollama store. It needs approximately 30 GB additional free disk space during conversion and several GiB of RAM; conversion/inference may be very slow. Use the native BF16 bridge on the 3090 for quality. Q2_K is only a low-memory smoke-test path, not an equivalent numerical reproduction of BF16.

On a shared Linux host, run the script within a dedicated CPU/memory-limited job rather than competing with production services. The returned answer, if successful, is saved in `.smoke/response.json`.
