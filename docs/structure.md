# Project structure

```
.
├── src/lifemate/            inference package (installed with `pip install -e .`)
├── scripts/
│   ├── data/                build SFT and ASR training data from the organizers' TRAIN split
│   ├── train/               agent SFT, Gipformer fine-tune and export, release assembly
│   ├── infer/               vLLM server, local Docker-equivalent run, sharding, comparison
│   ├── setup/               base models, release checkpoints, ASR environment
│   └── get_weights.sh       download the final 5 adapters + ASR from the team HF repo
├── colab/                   molab/Colab driver and round-specific helpers
├── configs/
│   ├── release.sh           single source of model, vLLM and agent settings
│   └── splits/validation_ids.json   frozen 200 TRAIN ids used for every validation number
├── docker/                  submission image
├── datagen/                 synthetic data pipelines (see datagen/README.md)
│   ├── finetune/external/   distill, askread, ASR-style copies, external datasets
│   ├── finetune/data/distill/{c4,c5}/   synthetic samples for the 11 public-only apps
│   └── baseline/            teacher harness: DeepSeek agent on ToolEnv, split builder
├── synth/                   hand-written synthetic app catalogs and task generators
├── analysis/                local scorer and ASR analyses
├── tests/                   unittest suite
└── docs/                    documentation and competition records
```

## `src/lifemate/`: inference

| Module | Responsibility |
|---|---|
| `agent.py` | Orchestration prompts E1, E1D and E1P, request message, agent loop with the call guards |
| `ensemble.py` | `EnsembleChat` and `vote()`: step-level vote across LoRA members |
| `asr.py` | `GipformerASR`, the sherpa-onnx wrapper |
| `context.py` | Weekday reference table, ASR normalization, hotword phrases |
| `history.py` | Structured read-only history and observed IDs |
| `llm.py` | Loopback-only OpenAI-compatible client, `merge_system` |
| `toolenv.py` | Imports the split's own `zaic_tools` and opens one env per sample |
| `data.py` | Reads the organizers' inputs only: items, catalog, audio paths, installed tools |
| `docker_predict.py` | Entry point inside the image: `/data` → `/result/submission.jsonl` |
| `cli.py` | `lifemate` CLI: `inspect`, `smoke`, `evaluate`, `submit`, `trace`, `validate-submission` |
| `submission.py` | Replays a submission through ToolEnv, merges shard directories |
| `metrics.py`, `models.py` | ASR error counts and tool F1; parameter count from safetensors metadata |

This package must stay importable in the slim Docker image. It depends only on the standard library at import time. sherpa-onnx is loaded lazily, and the LLM is reached over HTTP.

## `scripts/`

| Folder | Key files |
|---|---|
| `data/` | `prepare_agent_sft.py` writes the trajectories, two copies per sample: gold transcripts and Gipformer transcripts. `inject_recovery.py` adds recovery examples where a first search fails and the next call recovers. `make_validation_split.py` builds the frozen validation ids. `prepare_gipformer_sft.py`, `gen_tts_asr_text.py` and `run_tts.py` build the ASR training data. |
| `train/` | `train_agent_sft.py` trains the LoRA SFT. `train_gipformer.py`, `asr_targets.py` and `noise_bench.py` handle the ASR fine-tune and its noise augmentation. `export_gipformer.*` exports to ONNX. `build_release.sh` collects the release folder. |
| `infer/` | `serve.sh` starts vLLM with the adapters from `release.sh`. `docker_local.sh` runs the image's code path without Docker. `run_shards.sh` and `merge_submission.py` run in parallel shards. `compare_submissions.py` diffs two submissions. `asr_cache.py` caches transcripts. |
| `setup/` | `get_models.sh` downloads the pinned base models. `setup_asr_env.sh` builds the k2/icefall venv. `get_checkpoint.sh` and `upload_release.sh` handle the inherited release repo. |

## `colab/`

- `p1_repro.sh` is the driver used for every adapter, ASR model and submission. Each step resumes from the Hugging Face repo, so it can be rerun after a sandbox dies.
- `distill_e1p.py` converts team data in TRAIN format to E1, E1D or E1P trajectories.
- `vnew_score.py` and `g6_persample.py` score the V-new holdout and compare configurations sample by sample.
- `calc_label.py`, `notes_gen.py` and `add_notes.py` build the "Tính:" note experiment, which is not in the final release.

## `docker/`

- `Dockerfile`: the image layout required by the organizers' guide. The code goes in `/code`, the weights in `/code/models` and the training code in `/code/training_code`.
- `build.sh build|test|export`: builds the image, runs it offline on `public_test`, and exports `zac2026_<team>.tar.gz` with its MD5.
- `flags.sh` sources `configs/release.sh` and turns it into `LIFEMATE_*` variables. `predict.sh` starts vLLM on loopback, then runs the predictor.

## What does not belong here

- **Organizer data.** `data/train+public_test/` is listed in `.gitignore`, so it is never committed.
- **Weights and generated data.** They live in the team's private Hugging Face repo, `tkhangg0910/lifemate-p1-repro`.
- **Secrets.** `HF_TOKEN` and `LLM_API_KEY` are read from the environment or from `.env`, and are never written to tracked files.
- **Round-specific experiments in `src/lifemate/`.** New behaviour goes behind a `LIFEMATE_*` variable that is off by default, for example `LIFEMATE_VOTE` or `LIFEMATE_HOTWORDS_SCORE`. That way the release configuration stays reproducible.
