# tiny-gpt

**[▶ Live demo](https://tiny-gpt.onrender.com)** · [API docs](https://tiny-gpt.onrender.com/docs)  *(free hosting: the first visit after a quiet spell takes about a minute to wake up)*

A small GPT built from scratch with the same stack AI labs use (**Python + PyTorch**), served by a **FastAPI** streaming backend to a live dashboard and packaged with **Docker**. You can see inside it while it trains: attention heads, the logit lens, a BPE tokenizer and token-by-token generation.

![tiny-gpt dashboard in demo mode: loss curve, architecture, samples over training, live generation with next-token probabilities, attention arcs and the logit lens](docs/screenshot.png)

```
 ┌──────────── Python backend (FastAPI + uvicorn) ────────────┐            ┌──────── Browser ────────┐
 │  BPE tokenizer (from scratch)                              │            │  loss curves            │
 │  GPT in PyTorch (from scratch, no Hugging Face)            │  HTTP +    │  architecture + params  │
 │  training loop: AdamW, warmup + cosine, clipping           │──  SSE  ──▶│  samples over time      │
 │  checkpoints: save, resume, load for generation            │  stream    │  attention arcs         │
 │  inspection: attention, logit lens · token streaming       │            │  logit lens · tokenizer │
 └────────────────────────────────────────────────────────────┘            └─────────────────────────┘
```

## Quick start

```bash
pip install -r requirements.txt     # PyTorch, FastAPI, uvicorn (CPU is fine)
python serve.py                     # open http://localhost:8000 and press Train
                                    # interactive API docs at http://localhost:8000/docs
```

Or try the **public demo** locally with Docker, with no Python setup. It's exactly what gets deployed:

```bash
docker compose up --build           # http://localhost:8000 (pretrained model, explore-only)
```

Train without the browser, on any text: a file, or a whole folder of files.

```bash
python train.py --steps 2000                                   # built-in stories
python train.py --data my_book.txt --preset medium --steps 5000
python train.py --data path/to/code --glob "*.py" --vocab 1024 --out checkpoints/code.pt
```

Then use the trained model:

```bash
python generate.py --ckpt checkpoints/code.pt --prompt "def " --tokens 200
python serve.py --load checkpoints/code.pt                     # explore it in the dashboard
python train.py --resume checkpoints/code.pt --data path/to/code --glob "*.py" --steps 4000
```

## Checkpoints

A checkpoint holds everything needed to generate text or resume training exactly where it stopped: the weights, the AdamW optimizer state, the tokenizer's merge list, both configs and the loss history. It's written atomically and loaded with `torch.load(weights_only=True)`, so a checkpoint file can never run code. The server autosaves to `checkpoints/latest.pt` whenever training pauses or finishes.

`--slim` saves the weights without the optimizer state (a third of the size). That's enough to generate and inspect, but not to resume training, which is right for shipping a demo. `models/stories.pt` is one of those: the small model trained for 1,500 steps on the built-in stories.

## Demo mode (for a public deployment)

```bash
python serve.py --demo --load models/stories.pt
```

A deployed site has one server and one model, shared by every visitor. So demo mode:

- **Refuses training, pausing and resetting** with `403` at the API, not just by hiding buttons, so one visitor can't wipe the model for everyone or hog the CPU.
- **Never writes files.** The Docker image runs it on a read-only filesystem.
- **Caps generation** at 200 tokens and allows 2 generations at a time. Extra requests get `429`, and the page says "try again in a moment".
- **Shows the training history** that's stored in the model file, so visitors still see the loss curve and how the samples improved.

Visitors can generate text, watch the next-token probabilities, explore attention, read the logit lens and replay the tokenizer. Each visitor's actions only affect their own screen. Set `TINYGPT_REPO_URL` to show a "Source on GitHub" link.

## Deploy

The Docker image *is* the demo, so any host that runs Docker works. Nothing runs on your computer.

- **Hugging Face Spaces** (free: 2 CPUs, 16 GB RAM). Create a Space with the **Docker** SDK, push this repo to it, and add `app_port: 8000` to the Space's README header.
- **Render** (free tier: small CPU, sleeps when idle). Create a **Web Service** from the GitHub repo and choose **Docker**. Render sets `$PORT` and the image uses it.

## What it shows

| Panel | What you see |
| --- | --- |
| **Loss** | Train and validation loss against the *chance* line, ln(vocab). Everything below that line has been learned. |
| **Architecture** | Every component, its tensor shape and its share of the parameters. |
| **Samples** | Text the model writes every 100 steps: noise → words → grammar. |
| **Prompt** | Streamed generation with token boundaries shown, plus the next-token probability distribution. |
| **Attention** | All heads as heatmaps. Pick one, and arcs show which earlier tokens each token reads from. |
| **Logit lens** | The model's guess for the next token, read out after *every* layer. Green outlines mark layers that already get the real next token right. |
| **Tokenizer** | Replay BPE merge by merge and watch characters fuse into subwords. |

## The model

A decoder-only transformer with the same design as GPT-2: token + position embeddings → *N* × [LayerNorm → causal multi-head self-attention → residual, LayerNorm → MLP (GELU) → residual] → LayerNorm → logits tied to the embedding.

| Preset | Layers | Heads | Width | Context | Parameters |
| --- | --- | --- | --- | --- | --- |
| tiny | 2 | 2 | 64 | 64 | 0.14M |
| small (default) | 4 | 4 | 128 | 128 | 0.88M |
| medium | 6 | 6 | 192 | 128 | 2.8M |

On a 4-thread laptop CPU the small model trains at **~16,000 tokens/s**. It gets from random noise to grammatical stories (validation loss 6.26 → 0.59) in **300 steps, about 45 seconds**.

## How this maps to production LLMs

| Piece | Here | At scale |
| --- | --- | --- |
| Framework | PyTorch | PyTorch (OpenAI, Meta), JAX (Google DeepMind) |
| Attention kernel | `scaled_dot_product_attention` (FlashAttention on GPU) | FlashAttention, custom CUDA / Triton kernels |
| Tokenizer | Byte-level BPE, written in Python | Byte-level BPE in Rust (tiktoken, HF tokenizers) |
| Optimizer | AdamW, warmup + cosine decay, grad clipping, no decay on norms/biases | Same recipe, plus mixed precision (bf16) |
| Hardware | 1 CPU | Thousands of GPUs / TPUs |
| Parallelism | none | Data, tensor and pipeline parallel (FSDP, Megatron, DeepSpeed) |
| Serving | FastAPI + uvicorn, Pydantic validation, Server-Sent Events | vLLM / TensorRT-LLM / SGLang with KV cache and batching, streamed over SSE |
| Packaging | Docker (CPU PyTorch, non-root, healthcheck), docker compose | Containers on Kubernetes / cloud GPU fleets |

## Backend API

| Endpoint | |
| --- | --- |
| `GET /api/state` | Config, parameter breakdown, full training history |
| `GET /api/events` | SSE stream: `step`, `eval`, `sample`, `status`, `reset` |
| `POST /api/train` | `{"action": "start" \| "pause" \| "reset", "preset": "small"}` |
| `POST /api/inspect` | `{"prompt"}` → tokens, next-token probabilities, attention `[layer][head][q][k]`, logit lens |
| `POST /api/generate` | `{"prompt", "max_tokens", "temperature"}` → `data: {"id", "text"}` … `data: [DONE]` |
| `POST /api/tokenize` | `{"text", "max_merges"}` → tokens after the first *N* merges |
| `GET /api/merges` | Every BPE merge, in learning order |
| `GET /docs` | Interactive OpenAPI docs, generated by FastAPI |

Request bodies are validated by Pydantic, so bad input gets a clear 422 error. Training runs in a background thread. Model calls are synchronous endpoints that FastAPI runs in its thread pool, and a lock lets them interleave with training steps, so you can probe the model *while* it learns. Live events cross from the training thread to the async event loop with `call_soon_threadsafe`, and several browser tabs can watch one run.

## Project layout

```
gpt/
  tokenizer.py   byte-level BPE: train, encode, decode, partial-merge replay
  model.py       GPT: attention, MLP, blocks; capture hooks for attention + residual stream
  trainer.py     batching, training step, eval, sampling, inspection, checkpoints
  server.py      FastAPI backend: REST + SSE, Pydantic request models
  data.py        built-in corpus (generated stories), a text file, or a folder of files
serve.py         start backend + dashboard (fresh, --load a checkpoint, or --demo)
train.py         command-line training, with --resume and --slim
generate.py      stream text from a saved checkpoint
models/          the pretrained demo model (slim checkpoint)
web/             dashboard (vanilla JS, canvas + SVG, no build step)
tests/           unit tests (model, tokenizer, checkpoints, data, API, demo mode)
js-engine/       the same transformer in plain JavaScript with hand-derived backprop
Dockerfile       the public demo image (CPU PyTorch, non-root, healthcheck, honours $PORT)
docker-compose.yml  run the demo locally on a read-only filesystem
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m unittest discover -s tests -t .
node js-engine/gradcheck.js
```

The tests verify that:
- the model is causal (changing future tokens never changes past predictions)
- the inspectable attention path matches the fused FlashAttention path
- attention rows are valid probability distributions
- an untrained model sits at chance loss
- the model can memorize a batch
- the tokenizer round-trips any Unicode text, and partial merges replay correctly
- a saved and reloaded model gives identical outputs, and resumed training carries on with its history
- every API endpoint works, generation streams until `[DONE]`, bad input is rejected, and training autosaves on pause
- demo mode refuses training and reset, never writes files, caps generation, and sheds load with `429`

CI (GitHub Actions) runs all of it on every push. It then builds the Docker image, starts it on a read-only filesystem, and checks that it serves the demo, refuses training and streams generated text.

## `js-engine/`: backprop by hand

Before PyTorch, the same transformer was written in plain JavaScript with **every backward pass derived by hand**: LayerNorm, attention, GELU, softmax with cross-entropy, and AdamW. A numerical gradient check confirms it to a relative error of 3.6e-7. It trains in the browser through a Web Worker. Comparing the two shows exactly what autograd and optimized kernels buy you: about 60× the throughput on the same CPU.

## Roadmap

- [ ] KV cache for generation, and a visual of what gets cached
- [ ] CUDA / mixed precision / `torch.compile` when a GPU is available
- [ ] Export trained weights so `js-engine/` can run the PyTorch-trained model fully in the browser
- [ ] Automatic head labelling (previous-token heads, induction heads)

## Credits

The code in this repository was written for this project. The ideas it implements come from these papers and open-source projects:

- **Transformer:** Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017).
- **GPT-2:** Radford et al., [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (OpenAI, 2019). The architecture, initialization, weight tying and the tokenizer's pre-split pattern (adapted) follow it.
- **Byte-pair encoding:** Sennrich et al., [*Neural Machine Translation of Rare Words with Subword Units*](https://arxiv.org/abs/1508.07909) (2016), in GPT-2's byte-level form.
- **AdamW:** Loshchilov & Hutter, [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101) (2017).
- **Logit lens:** nostalgebraist, [*interpreting GPT: the logit lens*](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens) (2020).
- **Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) and [llm.c](https://github.com/karpathy/llm.c)** (MIT). The training setup follows nanoGPT's conventions, and `js-engine/` follows llm.c's layout of forward and backward functions.
- **Libraries:** [PyTorch](https://pytorch.org), [FastAPI](https://fastapi.tiangolo.com), [uvicorn](https://www.uvicorn.org), [Pydantic](https://docs.pydantic.dev).

Built with the help of an AI coding assistant.

## License

MIT
