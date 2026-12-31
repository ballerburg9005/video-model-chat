# Wan DiT latent chat (experimental)

Unlike VILA-U, Wan has no native vocabulary logits or text generation head. This readout uses the **actual frozen Wan2.2 TI2V 5B video diffusion transformer** to select between candidate event descriptions. It never uses the VAE, produces no video pixels, does not call a video-generation pipeline, and does not train any weights.

## Room chat: no manual scene or hypotheses

```bash
python wan_dit_chat.py room
```

The room is a fixed living-room description with a seated conversation partner. Your current line becomes the visitor's quoted utterance, and up to two previous exchanges become text context in the next latent rollout. Type `/reset` to clear that history and `/quit` to exit. No images, speech audio, or persistent visual state are generated.

In Wan-only mode (no extra model) the DiT automatically ranks four **predefined visible reactions**: attentive nod, disagreement, puzzled expression, or speaking/gesturing. It can abstain. These are reaction hypotheses, not newly generated dialogue.

For actual candidate sentences instead, use an already-installed local Ollama model as a **proposal-only** component:

```bash
python wan_dit_chat.py room --proposer auto
# or choose an installed model explicitly:
python wan_dit_chat.py room --proposer YOUR_INSTALLED_OLLAMA_MODEL
```

`auto` chooses the smallest installed apparent non-embedding model of at most 8 GiB from the loopback Ollama server; no downloads are initiated. The proposer enumerates 2–4 short contrasting utterances; it never judges them. Wan's readout ranks the alternatives in the room scene, all with the same speaking behavior. Each candidate and score is shown. This does **not** make Wan a native text model. Wan was not trained with an audio or language-output head, and the semantic quality of ranking dialogue text is unverified. The system may choose an incorrect sentence or abstain; it cannot invent words beyond the proposals.

Options: `--room-scene '...'` sets the room, `--history-turns 0..4` adjusts text memory, and `--question 'Hello'` performs one turn without the input loop. The original `chat` and `ask` modes remain intact. No additional libraries or Wan weights are required.

For reference, the user's initial water experiment ranked the incorrect rigid-cube hypothesis first (1.004281 vs 1.005387 for the spreading-water hypothesis); the 0.11% margin correctly triggered abstention. Observed peak CUDA memory was 10.64 GiB allocated / 10.67 GiB reserved on their RTX 3090. This verifies that specific configuration ran, not that the readout understands physics or dialogue.

## Run (existing conda environment, RTX 3090)

```bash
cd video-model-chat
git pull --ff-only
conda activate demon-eye
python -m pip install -r requirements-wan.txt
python wan_dit_chat.py fetch
python wan_dit_chat.py chat
```

The requirements file does not list PyTorch, torchvision or torchaudio. Keep your existing CUDA-enabled PyTorch (2.4+ recommended; tested CPU forward on 2.6.0). The Wan requirements upgrade Hugging Face Hub to a version compatible with Diffusers; they do not require reinstalling VILA-U weights. Fetch downloads Wan's transformer and UMT5 text encoder, tokenizer, and small configs into `.models/wan/` (~21–23 GB of weights, allow at least 30 GB free disk). No VAE or 14B experts downloaded. No network use during inference except the optional local Ollama proposer.

If a reused conda environment contains `peft==0.15.2`, Diffusers refuses to import. The requirements pin PEFT 0.17.1; to repair an existing installation without touching PyTorch or cached weights, run `python -m pip install --no-deps peft==0.17.1` and restart chat (no `fetch` needed).

Manual chat asks for the question, a neutral scene description, and 2–8 plausible event continuations separated by `|`. Example:

```bash
python wan_dit_chat.py ask \
  --question 'What happens when a person releases a stone over a pond?' \
  --scene 'A person releases a small solid stone from their open hand above a still pond on Earth.' \
  --candidate 'The stone falls down into the pond and splashes.' \
  --candidate 'The stone flies upward into the sky.'
```

The code answers with the DiT's highest-scoring candidate or abstains. The question is a user-facing label in manual mode; the neutral setup and event descriptions are what actually condition Wan. Candidate descriptions should be concrete, mutually distinct, and visually observable. Avoid leaking the answer into the neutral setup.

### Question-only terminal mode (optional)

If you already run an Ollama server on `127.0.0.1:11434`, a small local model can act as a hypothesis **proposer**, not answerer or judge:

```bash
python wan_dit_chat.py chat --proposer YOUR_INSTALLED_OLLAMA_MODEL
```

Its scene and all candidate descriptions are printed before DiT scoring; its model is requested to unload before Wan runs. The DiT alone ranks the candidates. This mode is not unrestricted native Wan text generation. The proposer can introduce biases in the candidate set, and Wan cannot choose a candidate that was never proposed. Manual mode avoids this dependency entirely.

## Method: latent self-consistency readout

1. Encode the neutral scene and each candidate extension separately with Wan's frozen UMT5 encoder (conditioning only).
2. Start from Gaussian noise. Roll out a short internal latent scene with only the neutral scene condition (no answer candidate sees or affects this trajectory). The default is 33 frame-equivalents at 320×512 pixel-equivalent resolution, 9×20×32 latent locations and 48 channels. The actual operation is latent-only. Shifted Euler integration is used instead of the full pipeline's UniPC solver.
3. Re-noise this same generated latent scene at several flow noise levels, using exactly the same noise for each candidate and the neutral baseline. In Wan's flow convention, `x_sigma = (1-sigma)*x0 + sigma*epsilon` and the target velocity is `epsilon - x0`.
4. Evaluate the original DiT's velocity prediction with each candidate condition and compute mean squared error against that target, restricted by default to the latter half of the latent temporal axis. Lower paired error is better. Divide the candidate's loss by the neutral condition's loss for each probe, then average the ratios over probe levels and seeds.
5. Choose the lowest error if the gap to the second candidate is at least 0.5% and the winner is repeated in at least 2/3 of the seeds; otherwise print ABSTAIN. These are engineering heuristics, not calibrated posterior probabilities. A ratio below 1 means that condition reduced the DiT's error relative to the neutral prompt, not that it is true.

The idea adapts the [Diffusion Classifier](https://arxiv.org/abs/2303.16203) from classification of existing images to scoring hypotheses on video latents imagined by the model itself. It is an experiment in extracting conditional dynamics, not an established method for reliable question answering. Self-generated latents can be ambiguous and inherited visual/text priors can create spurious rankings. No physical or social understanding accuracy has been established. Abstract/nonvisual questions are poor fits; the optional proposer explicitly rejects such questions. This is not a hidden LLM that can emit arbitrary conversation.

## Resource budget

- Exact checkpoint: [Wan-AI/Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/b8fff7315c768468a5333511427288870b2e9635), pinned revision `b8fff7315c768468a5333511427288870b2e9635`.
- 5B single DiT (30 layers), UMT5-XXL frozen encoder. Native BF16; swap encoder and transformer between GPU and RAM, never both resident in VRAM simultaneously. Approximately 10 GB of DiT weights and 11 GB of encoder weights. The 24 GB GPU / 32 GB RAM target is a design estimate; peak memory and runtime must be measured on the 3090. The CLI reports peak CUDA allocated and reserved GiB per question. The optional `--encoder-device cpu` keeps UMT5 on CPU and can be very slow.
- 1,440 patch tokens at defaults, 16 Euler steps, 3 independent seeds, 3 noise levels. With two candidates that is 123 DiT forward calls per answer (96 rollout + 27 probe); not an interactive-token latency chatbot.
- Faster exploratory run, less reliable because it uses one seed:

```bash
python wan_dit_chat.py chat --height 256 --width 384 --frames 17 --steps 8 --seeds 17 --sigmas 0.55
```

- `--model-dir /path/to/checkpoint` selects a local Diffusers directory (global options before subcommand). No download unless `fetch` is called. Only use compatible 48-channel TI2V 5B weights. The pinned fetch is the reproducible reference.
- A small benchmark calls the real DiT on two explicit visual controls and two exploratory physics/social cases. Four hand-written examples are not a statistical validation set.

```bash
python wan_dit_chat.py benchmark --json
python -m unittest test_wan_room test_wan_dit_chat test_bridge -v
python smoke_wan.py
```

`smoke_wan.py` uses a tiny randomly initialized actual Diffusers Wan 3D DiT. It validates expanded timesteps, latent rollout, velocity scoring and candidate-order invariance; it does not establish pretrained accuracy. A proper semantic evaluation must include neutral scenes, counterbalanced answer order, held-out human-labeled events, random/unrelated DiT weights, and an encoder-only or proposer-only baseline.

## Upstream references

- [Official 5B checkpoint/config](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/blob/b8fff7315c768468a5333511427288870b2e9635/transformer/config.json)
- [Official flow scheduler config](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/blob/b8fff7315c768468a5333511427288870b2e9635/scheduler/scheduler_config.json)
- [Diffusers Wan pipeline v0.35.2](https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/pipelines/wan/pipeline_wan.py)
- [Diffusers Wan 3D transformer v0.35.2](https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/transformers/transformer_wan.py)
