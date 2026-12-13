# Installation

The project uses three separate Python environments. Inference, LoRA training and ASR training pin incompatible torch and CUDA stacks, so they cannot share one venv.

| venv | Purpose | Created by |
|---|---|---|
| `.venv` | vLLM server, agent, evaluation | `uv pip install -e ".[infer]"` |
| `.venv-train` | LoRA SFT with Unsloth, TRL and PEFT | `uv pip install -e ".[sft]"` |
| `.venv-asr` | Gipformer fine-tune with k2, kaldifeat and icefall | `scripts/setup/setup_asr_env.sh` |

## Prerequisites

- Linux with an NVIDIA GPU of at least 24 GB. The image targets an A30 24 GB. Training ran on an RTX PRO 6000.
- Python 3.11 to 3.13 and [uv](https://github.com/astral-sh/uv).
- Docker with the NVIDIA runtime, only to build the submission image.
- The organizers' data kit. Its license does not allow redistribution, so it is not included here.
- A Hugging Face token with read access to `tkhangg0910/lifemate-p1-repro`. This private repo holds the adapters, the ASR checkpoints and the generated data. Ask the owner to add your account.
- An `LLM_API_KEY` for the DeepSeek endpoint. You need it only to regenerate synthetic data with `datagen/` or the notes experiment.

## Steps

### 1. Clone

```bash
git clone https://github.com/tkhangg0910/zac2026-lifemate.git
cd zac2026-lifemate
```

### 2. Organizer data

Unpack the kit so that each split folder carries its own `zaic_tools` package:

```
data/train+public_test/
├── train/         train.jsonl, train_tools_catalog.json, audio, environments, zaic_tools/
└── public_test/   public_test.jsonl, public_test_tools_catalog.json, audio, environments, zaic_tools/
```

`lifemate.toolenv` always imports `zaic_tools` from the split being run, so the kit layout must stay as shipped.

### 3. Secrets

```bash
cat > .env <<'EOF'
HF_TOKEN=<read token>
LLM_API_KEY=<only for datagen>
EOF
set -a && . ./.env && set +a
```

`.env` is listed in `.gitignore`. Never commit tokens.

### 4. Inference environment and weights

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[infer]"
bash scripts/get_weights.sh
```

`get_weights.sh` creates:

```
outputs/release/lifemate-final/
├── llm-lora-p1/     lead adapter (HF folder llm-lora-cz)
├── llm-lora-cz2/  llm-lora-cz3/  llm-lora-e1/  llm-lora-dx/
└── asr-gipformer/   ONNX ASR (HF folder asr-gipformer-r42)
models/qwen3.5-4b/   Qwen/Qwen3.5-4B @ 851bf6e8
```

### 5. Run

```bash
GPU_MEM=0.85 bash scripts/infer/serve.sh                                   # terminal 1
bash scripts/infer/docker_local.sh public_test outputs/pub_ens5zr          # terminal 2
```

### 6. Training environments (optional)

```bash
uv venv .venv-train --python 3.12 && uv pip install --python .venv-train/bin/python -e ".[sft]"
bash scripts/setup/setup_asr_env.sh        # .venv-asr; torch 2.8 cu128, which works on Blackwell sm_120
bash scripts/setup/get_models.sh           # adds models/gipformer1.5-68m-rnnt, the starting point of the ASR fine-tune
```

On molab or Colab, `colab/p1_repro.sh` builds its own venvs under `/tmp`. Skip this step there.

## Verify

```bash
PYTHONPATH="src:." .venv/bin/python -m unittest discover -s tests       # 21 tests, 5 need the kit
.venv/bin/python -m lifemate.cli inspect                                # sample counts per split, CUDA available
curl -s http://127.0.0.1:8000/v1/models | python -m json.tool           # base + 5 adapters listed
```

When a public-test run is finished, check it:
- `outputs/pub_ens5zr/submission.jsonl` should contain 634 rows with no duplicate ids.
- `.venv/bin/python -m lifemate.cli validate-submission --file outputs/pub_ens5zr/submission.jsonl` replays every row through ToolEnv.
