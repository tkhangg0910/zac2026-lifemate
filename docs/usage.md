# Usage guide

This guide assumes you have finished [installation](installation.md): the kit is in `data/train+public_test/` and the weights are in `outputs/release/lifemate-final/`.

## 1. Predict on a split, local

```bash
GPU_MEM=0.85 bash scripts/infer/serve.sh                                     # terminal 1
bash scripts/infer/docker_local.sh public_test outputs/pub_ens5zr            # terminal 2
bash scripts/infer/docker_local.sh public_test outputs/try20 --limit 20       # quick check on 20 samples
```

- Output: `outputs/<name>/submission.jsonl`, one line per sample with `id`, `tool_calls`, `state_hash` and `time` in ms. Per-sample traces go to `outputs/<name>/logs/`.
- To measure a single adapter, set `ENSEMBLE=""` for **both** commands. `serve.sh` then loads only the lead adapter, and the agent stops voting.
- To compare two runs: `.venv/bin/python scripts/infer/compare_submissions.py a/submission.jsonl b/submission.jsonl`.

Expected on molab, RTX PRO 6000: about 3.5 s per sample on average, about 9 s at most, 634 rows.

## 2. Build and test the submission image

```bash
TEAM=<team> bash docker/build.sh build     # image zac2026_lifemate_<team>:v1; checks every adapter, the ASR and the base model
TEAM=<team> bash docker/build.sh test      # runs /code/predict.sh on public_test with --network none -> result_docker/
TEAM=<team> bash docker/build.sh export    # zac2026_<team>.tar.gz + .md5
```

The scoring command from the organizers' guide:

```bash
docker run --rm --gpus '"device=0"' --network none \
  -v /path/to/data:/data:ro -v /path/to/result:/result \
  zac2026_lifemate_<team>:v1 bash /code/predict.sh
```

The image reads exactly one split from `/data` and writes `/result/submission.jsonl` and `/result/logs/`.

## 3. Train, molab or Colab

`colab/p1_repro.sh` runs every training and prediction step. Run it from the repo root with `HF_TOKEN` exported and `W` set to a scratch directory outside the repo. The default for `W` is `/marimo`.

Rebuild the final system:

```bash
SEED=42 NOISE=1 bash colab/p1_repro.sh asrfinal              # noise-trained ASR gip_final_r42
bash colab/p1_repro.sh data train                            # lead base p1: E1P, full TRAIN, recovery x2
M=dx  ORCH=E1P SEED=2026 EXTRA=dx_distill.jsonl bash colab/p1_repro.sh member
M=e1  ORCH=E1  REC=0 SEED=1234                  bash colab/p1_repro.sh member
M=d1  ORCH=E1D REC=1 SEED=777                   bash colab/p1_repro.sh member
M=cx  ORCH=E1P REC=1 SEED=3407 EXTRA=c4all_e1p.jsonl bash colab/p1_repro.sh member
M=cx2 BASE=dx SEED=4242 EXTRA=c4all_e1p.jsonl   bash colab/p1_repro.sh member
M=cx3 BASE=d1 SEED=777  EXTRA=c4all_e1d.jsonl   bash colab/p1_repro.sh member
M=cz  BASE=cx  EXTRA=c5all_e1p.jsonl SEED=3407  bash colab/p1_repro.sh member
M=cz2 BASE=cx2 EXTRA=c5all_e1p.jsonl SEED=4242  bash colab/p1_repro.sh member
M=cz3 BASE=cx3 EXTRA=c5all_e1d.jsonl SEED=777   bash colab/p1_repro.sh member
```

Then predict with the final ensemble:

```bash
ASR_SRC=models/gip_final_r42 LEAD=cz ENS='cz2:E1P cz3:E1D e1:E1 dx:E1P' NAME=ens5zr bash colab/p1_repro.sh predict
SPLIT=private_test ASR_SRC=models/gip_final_r42 LEAD=cz ENS='cz2:E1P cz3:E1D e1:E1 dx:E1P' NAME=priv_ens5zr bash colab/p1_repro.sh predict
```

Notes:
- `BASE=<member>` reuses the data of another member. `EXTRA` appends files from the HF folder `extra/`.
- One member takes 1.3 to 3.5 h on one RTX PRO 6000.
- If the sandbox dies, rerun the same command. Checkpoints are pushed to the HF folder `ckpt_<M>/` every 4 minutes.
- `predict` checks the row count against the split and makes sure there are no duplicate ids. It then validates with `zaic_tools` and uploads to the HF folder `submissions/<NAME>`.

## 4. Validate a change

Every released adapter saw the 200 validation ids, so changes are measured on **NOVAL twins**: the same recipe trained with `NOVAL=1`.

```bash
VSEEN=1 VTAG=T5a M=vc ENS='vd:E1P vg:E1D vb:E1P vh:E1P' bash colab/p1_repro.sh val
for S in 11 22 33; do
  ASRC=asr_val/gip_s$S VTAG=T5_s$S M=vc ENS='vd:E1P vg:E1D vb:E1P vh:E1P' bash colab/p1_repro.sh vasr
done
```

- **V-seen** covers the 200 validation ids, with gold transcripts in `val` or held-out ASR transcripts in `vasr`, over 3 ASR seeds. The ensemble gain shows up only on ASR input.
- **V-new** is the c4 holdout: 116 samples on the public-only apps, scored with `colab/vnew_score.py`.
- `colab/g6_persample.py` compares two configurations sample by sample.

Write the gate threshold down before running, and average at least 2 runs.

## 5. Regenerate synthetic data

See [datagen/README.md](../datagen/README.md). It needs `LLM_API_KEY`, the TRAIN kit, and the public `tools_catalog.json` plus `zaic_tools`, copied into a fake root.

## Common problems

| Symptom | Cause and fix |
|---|---|
| `missing outputs/release/...; run scripts/setup/get_checkpoint.sh` | The weights are not downloaded. Run `scripts/get_weights.sh` with a token that can read the private repo. |
| `Run each split in a separate Python process` | `zaic_tools` from another split is already imported. Start a new process for each split. |
| A sample times out near 27 s | The GPU is too slow or shared. Do not judge latency on a T4, where a single adapter already reaches the deadline. |
| FlashInfer sampler JIT errors on molab | `export VLLM_USE_FLASHINFER_SAMPLER=0`. |
| Sandbox dies during prediction | Training and vLLM were running in the same sandbox. Run them one after the other. |
| Two runs of the same config differ | vLLM greedy output is not bit-exact across batch shapes and prefix-cache states. Expect ±0.3 for the ensemble. |
