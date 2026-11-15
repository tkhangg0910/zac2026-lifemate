# LifeMate solution (Zalo AI Challenge 2026, Track 1)

Release **ens5zr** (public test **70.03**, 2026-11-15). A spoken Vietnamese request becomes tool calls on the sample's single
`ToolEnv`: Gipformer ASR on CPU (fine-tuned with noise augmentation), then a Qwen3.5-4B agent where **five LoRA adapters vote
step by step** (LEAD `cz`, then `cz2`, `cz3`, `e1`, `dx`), served by one local vLLM.

## Run

```bash
bash /code/predict.sh        # no arguments: reads /data/<split>, writes /result/submission.jsonl
bash /code/start_jupyter.sh  # JupyterLab on port 9777 (password zac2026) for predict_notebook.ipynb
```

Every setting is fixed in `/code/flags.sh`, which sources `/code/configs/release.sh` (the file local evaluation uses too).

1. `predict.sh` starts a vLLM server on 127.0.0.1:8000 (loopback only; the container needs no network) with the base model and
   the LoRA adapter, and prints the model load time.
2. It runs the samples one at a time, in file order, with `python3 -m lifemate.docker_predict`, and prints the mean and
   maximum time per sample.
3. `predict_notebook.ipynb` runs the same code cell by cell (seed, load, read, predict) and writes
   `/result/jupyter_submission.jsonl` with the same rows.

| Output | Content |
| --- | --- |
| `/result/submission.jsonl` | One line per sample: `id`, `tool_calls` (`env.get_tool_calls()`), `state_hash` (`env.get_state_hash()`), `time` in ms measured from before the audio is read. Written and flushed after every sample |
| `/result/logs/trace.jsonl` | Every LLM turn, every proposed and executed call, and how each sample ended |
| `/result/logs/vllm.log` | vLLM server log |

`zaic_tools` is imported from `/data/<split>` (never from a copy in the image), and app data is read and changed only through
`ToolEnv` (one per sample, created once). A sample whose agent loop fails still gets its line: the calls already made on its
ToolEnv and that state's hash.

## Pipeline

1. **ASR.** Gipformer 1.5 (68M RNN-T, g-group-ai-lab), fine-tuned by us on all TRAIN recordings and exported to ONNX.
   - sherpa-onnx on CPU, modified beam search, 8 threads, about 0.07 s per recording (same text as on GPU).
   - The current request and every user turn of the history are transcribed, then lower-cased.
2. **Prompt.** One system message with the rules (when to act, ask back with `sys.ask_missing_info`, or stop), the read-only
   history (earlier requests, the calls already made and their results), the context (time, place, user profile, a weekday
   calendar of the coming days, the Vietnamese name and description of every installed app), the request, and the JSON schemas
   of the installed tools.
3. **Agent loop.** At most 10 turns; each turn the LLM proposes one tool call (non-thinking, greedy). Before it reaches
   `env.call`, the call must pass three generic checks (no app is named in them):
   - it validates against the schema (`env.validate`) and every `x-ref` ID comes from an earlier result, the history or the
     context; otherwise the error goes back to the model and nothing is executed;
   - an identical call is never executed twice;
   - a read tool that came back empty twice is blocked (the model is told to ask back or move on).

   The result of an executed call goes back to the model. The loop ends when the model replies without a call, after 10 turns,
   or at the 27 s deadline of the sample (ASR included).
4. **Output.** The line is exactly `env.get_tool_calls()` and `env.get_state_hash()`.

**Step-level vote (on in this release).** Each turn the five adapters (`ENSEMBLE` in `/code/configs/release.sh`) propose a call
with their own prompt variant (E1P, E1P, E1D, E1, E1P); the call proposed by most adapters runs (exact match of tool and
arguments; ties go to the LEAD adapter), on the same single ToolEnv. `max_tokens` is 640.

## Models

| Model | Source | Released | Parameters |
| --- | --- | --- | ---: |
| Base LLM, text layers (`--language-model-only`) | Qwen/Qwen3.5-4B @ 851bf6e8, Apache-2.0 | 2026-02 | 4,205,751,296 |
| LoRA adapters `llm-lora-p1` (= cz, LEAD), `llm-lora-cz2`, `llm-lora-cz3`, `llm-lora-e1`, `llm-lora-dx` | ours: r16, alpha 32 on attention and MLP of the text layers | 2026-11 | 5 x 32,464,896 |
| ASR `asr-gipformer` (= gip_final_r42, noise-trained) | g-group-ai-lab/gipformer1.5-68M-rnnt, fine-tuned by us | 2026-11 | 69,650,000 |
| **Total loaded** | | | **4.44B (LLM 4.37B < 5B; system < 6B)** |

LLM context: 16,384 tokens (`--max-model-len 16384`). The image holds the base LLM because the LoRA adapters run on top of it at
inference; the vision tower in the checkpoint is not loaded.

## Data and training

- **Real data.** Only the organizer's TRAIN split (1,545 samples). The public and private test sets were never labelled or
  used for training, and no rule or prompt names an app that only appears in the test sets.
- **ASR.** All 5,036 TRAIN recordings (current requests and history turns). Number labels are written the way they are spoken
  ("2.500.000" as "hai triệu rưỡi", two and a half million); speed, SpecAugment, and noise augmentation (babble from other TRAIN
  recordings, coloured noise, hum, p 0.6, SNR 3 to 25 dB, reverb 0.2); 3 epochs, lr 2e-5, seed 42.
- **LLM (`llm-lora-p1`).** Every TRAIN sample becomes a chat trajectory: its gold calls are replayed in `ToolEnv` and must give
  the labelled results. Each sample appears twice, with the gold transcript and with the original Gipformer's transcript (real
  recognition errors on audio that ASR never trained on). 92 "recovery" trajectories add a failed search before the right one;
  the failed call carries no loss, so the model learns the recovery, not the mistake. Loss only on the model's own turns (calls,
  IDs, the decision to stop); free-text message fields (scored loosely by the metric) have weight 0.3. LoRA r16, 2 epochs,
  lr 1e-4, max length 16,384, seed 42.
- **Five adapters.** `e1` and `dx` use the TRAIN data above with prompt E1 / E1P; `dx` adds 2,420 distilled trajectories on TRAIN
  samples. `cz`, `cz2`, `cz3` (seeds 3407, 4242, 777) add synthetic samples for apps whose tool schema is in the public tools
  catalog but that have no TRAIN sample: tasks generated from the catalog schemas and checked by replaying the gold calls in our
  own simulator, two generations (c4: 993 samples, c5: 1,399 samples plus 347 self-corrected wordings). No public-test sample,
  audio, environment or history was used.

`/code/training_code/` is the repository code: its `README.md` gives the commands that rebuild the data
(`scripts/data/build_final_data.sh`) and retrain every checkpoint (`scripts/train/train_final.sh`), and the URLs of the base
models and of the released checkpoints and data (Hugging Face `tkhangg0910/lifemate-p1-repro`: `llm-lora-cz*`, `llm-lora-e1`,
`llm-lora-dx`, `asr-gipformer-r42`, `data_full_*`, `extra/c4all_*`, `extra/c5all_*`; frozen after the Docker deadline).

## Reproducibility and time

- Greedy decoding (temperature 0, vLLM seed 42), one sample at a time; seed 42 in the notebook, training and data scripts.
- Prefix caching stays on: two single-stream runs of 50 validation samples differed on 0 rows with it and 2 without.
- Time per sample with this code path on the 634 public-test samples (the run that produced the 70.03 file), one RTX PRO 6000
  Blackwell, single stream, five-adapter vote:

| 634 public samples, one stream | Value |
| --- | ---: |
| Mean time per sample, ASR included | 3.55 s |
| Slowest sample | 9.34 s |
| Samples over the 30 s limit | 0 |

Greedy decoding is not bit-exact across runs in vLLM: batching  and prefix-cache state
change a few low-margin choices. Two single-stream runs of the same 100 public samples agreed on 97; in the 3 others the model got
the identical prompt and picked a different amount at one turn. The Track 1 rules average five organizer runs in that case.
