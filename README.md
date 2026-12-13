# ZAC 2026 LifeMate: Spoken Vietnamese Tool-Use Agent

Final solution of our team for **Zalo AI Challenge 2026, Track 1 (LifeMate)**. Public test **70.15**, private test **59.22**.

## 📚 Documentation
| | |
|---|---|
| [⚙️ Architecture](docs/architecture.md) | System design, components and flow |
| [📁 Structure](docs/structure.md) | Project organization and responsibilities |
| [🚀 Installation](docs/installation.md) | Requirements and steps to run the project |
| [🧠 Technical decisions](docs/decisions.md) | Trade-offs and design justifications |
| [📖 Usage guide](docs/usage.md) | Inference, Docker, training, validation |
| [🔌 CLI](docs/api.md) | `lifemate` CLI, Docker entry point, `colab/p1_repro.sh` steps |
| [🧪 Testing](docs/testing.md) | How to run tests and what they cover |

Competition records: [submissions](docs/SUBMISSIONS.md) · [directions tried](docs/DIRECTIONS.md) · [lessons learned](docs/COMPETITION_LESSONS.md) · [synthetic data](datagen/README.md) · [full reproduction notes, Vietnamese](docs/REPRODUCTION_NOTES_vi.md)

---

## Description

A user speaks a request in Vietnamese, for example "book a meeting with Minh at 9 next Monday, remind me 15 minutes before". The system has to turn it into the **exact sequence of tool calls** on the user's phone apps. The apps are simulated by the organizers' `ToolEnv`.

Scoring is strict:
- If the final app state hash differs from gold, the sample scores 0.
- Otherwise it scores the F1 of the predicted calls against the gold calls.

The constraints are the same as on-device:
- Offline, one GPU, 30 s per sample including ASR.
- The LLM must be under 5B parameters with at most 16K context.

The solution chains three parts:
- **ASR:** a fine-tuned Gipformer RNN-T, trained with noise augmentation, running on CPU.
- **Agent:** Qwen3.5-4B with **5 LoRA adapters**. At every turn the adapters vote on the next call, and only the winning call is executed on the sample's single ToolEnv.
- **Synthetic data:** generated with a DeepSeek teacher and verified by replay. It teaches the agent apps that never appear in TRAIN.

| Round | Result |
|---|---|
| Public test, 634 samples | 70.03 submitted, 70.15 on an identical re-run |
| Docker solution | MD5 `ef230d9a8d374c9c9ed7150333bd5286` |
| Private test, 625 samples | 59.22 |

## Quick start

Reproduce the submitted run on the public test. You need Linux, one GPU with ≥ 24 GB, the organizers' kit in `data/train+public_test/`, and read access to the team's private Hugging Face repo.

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -e ".[infer]"
export HF_TOKEN=<your read token>
bash scripts/get_weights.sh                                                # 5 adapters, ASR, pinned Qwen3.5-4B
GPU_MEM=0.85 bash scripts/infer/serve.sh &                                  # vLLM + 5 adapters
bash scripts/infer/docker_local.sh public_test outputs/pub_ens5zr          # same code path as the Docker image
```

## Technologies used

| Area | Stack |
|---|---|
| LLM serving | vLLM 0.32.0, Qwen3.5-4B (`--language-model-only`, non-thinking, greedy), multi-LoRA |
| Fine-tuning | Unsloth, TRL, PEFT. LoRA r16, 2 epochs, lr 1e-4, bf16 |
| ASR | Gipformer 1.5 (Zipformer RNN-T, 68M), k2 / icefall for training, sherpa-onnx for inference |
| Data generation | DeepSeek V4.1 Flash as teacher, organizers' `zaic_tools` simulator for replay checks |
| Packaging | Docker on `vllm/vllm-openai:v0.32.0`, offline, `--network none` |
| Compute | molab RTX PRO 6000 sandboxes, Hugging Face Hub as checkpoint store |

## Quick installation

1. Create the inference venv: `uv pip install -e ".[infer]"`.
2. Place the organizers' kit in `data/train+public_test/`, then download the weights with `scripts/get_weights.sh`.
3. Serve with `scripts/infer/serve.sh`, then predict with `scripts/infer/docker_local.sh`.

Full steps, including the training and ASR environments: [docs/installation.md](docs/installation.md).

## Architecture (summary)

`lifemate.docker_predict` processes the samples one by one:
1. **ASR.** Transcribe the current audio and the history audio on CPU, then lower-case the text.
2. **Prompt.** Build the request in the E1, E1D or E1P format: rules, structured history, a weekday table, and the installed apps.
3. **Vote.** Ask all 5 adapters in parallel for the next call. The call with the most votes wins, and ties go to the lead adapter.
4. **Guard and execute.** Check schema, ID provenance, duplicates and retry caps before the call runs on the single ToolEnv.
5. **Write.** Append the sample's calls and its state hash to `submission.jsonl` once the loop ends.

`configs/release.sh` is the single source of settings for local runs and for the Docker image. Details: [docs/architecture.md](docs/architecture.md).

## Project structure

```
src/lifemate/   inference package: agent loop, ensemble vote, ASR, ToolEnv bridge, Docker predictor, CLI
scripts/        data prep, training (agent SFT, Gipformer), inference helpers, setup
colab/          p1_repro.sh: resumable end-to-end driver for molab/Colab (train, predict, validate)
configs/        release.sh (release settings), frozen validation split
docker/         Dockerfile, build/test/export script, entry point predict.sh
datagen/        synthetic data pipelines (distill, askread, c4, c5)
synth/          hand-written synthetic app catalogs and task generators
analysis/       scoring and ASR noise / hotword analysis
tests/          unittest suite for the agent guards, history, ToolEnv replay
docs/           design docs, submission log, directions, lessons
```

Details: [docs/structure.md](docs/structure.md).

---

Built on [Datyth/ZaloAI-Challenge-lifemate](https://github.com/Datyth/ZaloAI-Challenge-lifemate) @ `6ef76e0`, MIT, see `LICENSE`. The repository contains no organizer data, no weights and no tokens.
