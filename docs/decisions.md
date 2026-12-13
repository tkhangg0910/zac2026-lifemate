# Technical decisions

All public numbers come from the official leaderboard, on 634 samples. Validation numbers use the frozen 200 TRAIN ids in `configs/splits/validation_ids.json`. Re-running the same configuration moves the score by about ±0.3 for the ensemble and about ±2 for a single adapter. Any difference smaller than that is treated as noise. The full log is in [DIRECTIONS.md](DIRECTIONS.md) and [SUBMISSIONS.md](SUBMISSIONS.md).

## 1. Build on a strong public baseline instead of our own stack

Our first system scored **56.23** public. It used a spliced ASR, a Qwen "soup" LLM and our own distillation data. A faithful re-training of the public Datyth recipe scored **60.62**. We switched to that codebase completely. All later work ships as patches behind flags that are off by default, so the inherited behaviour stays reproducible.

## 2. Qwen3.5-4B, non-thinking, greedy

- Qwen3.5-4B fits under the 5B limit together with five r16 adapters, for 4.82B parameters in total.
- Thinking mode was about 5× slower and scored 3.6 points lower on unseen apps. The 30 s budget per sample, ASR included, makes that unaffordable.
- Greedy decoding with a fixed seed keeps runs comparable.
- `max_tokens` is 640 instead of 512, which leaves room for an optional short calculation line before a call.

## 3. Step-level vote of LoRA adapters, not output-level ensembling

The rules allow **exactly one ToolEnv per sample**, and every executed call is scored. So two complete trajectories cannot be run and compared afterwards. Instead, every adapter proposes the next call on the shared trajectory, the proposals are voted, and only the winner runs.

| Seats | Public |
|---|---|
| 1 | 60.62 |
| 3 | 63.07 |
| 5 | 64.70 |
| 7 | 66.91, which is −0.32 below the 5-seat system it extended, so rejected |

Trade-offs:
- Each step costs 5 parallel requests. vLLM keeps every LoRA resident, so the measured time is 3.5 s on average and about 9 to 11 s at most, well under the 27 s deadline.
- Diversity comes from different data, prompts and seeds, not from sampling. The five seats use three orchestrations: E1, E1D and E1P.
- Rejected alternative: a two-stage vote, first on the tool name and then on the arguments. It scored −0.28 on validation. The code remains under `LIFEMATE_VOTE=2stage`.
- Weight merging was not tried. The top teams used it as a cheaper way to combine adapters, see [COMPETITION_LESSONS.md](COMPETITION_LESSONS.md).

## 4. Guards reject a call before it runs

A bad call that executes changes the state hash and drops the sample to 0, so prevention is worth more than repair. Each guard is generic and names no app:
- schema validation,
- `x-ref` IDs must have been observed earlier,
- no identical call twice,
- a read tool is blocked after it returned empty twice.

A rejected call goes back to the model as an error, so the model can correct itself. Rejected alternatives:
- Post-processing rules such as "ask again when a number has no source" scored +0.2 at most, because many correct values come from calculations.
- `--ground-args` changed nothing: 48.15 against 48.18.

## 5. ASR: fine-tuned Gipformer on CPU, trained with noise, no hotwords

- **Gipformer, 68M parameters.** It is small enough to run on CPU next to vLLM. Fine-tuning on all TRAIN audio, with numbers labelled as they are read aloud, brought validation WER from 17.05% to 7.74%.
- **Lower-casing the transcript before the agent** was worth +8.0 public, as measured by the Datyth baseline.
- **Noise augmentation** went into the final ASR, `gip_final_r42`. The organizers could add noise to the scoring audio. With it, public went from 67.65 to 68.40.
- **Rejected ASR ideas:**
  - Context hotwords: −0.33 end to end.
  - TTS-augmented ASR: 68.64 against 71.87.
  - Word-level voting over 3 ASR seeds: WER −1.5% relative, with no fewer corrupted arguments.
  - GTCRN denoising before ASR: worse at every SNR.
  - PhoWhisper-large: it does not fit the parameter budget next to Qwen.
- **Known gap:** the agent sees only one 1-best transcript. Both top teams fixed this with a second ASR or n-best rewriting, see [COMPETITION_LESSONS.md](COMPETITION_LESSONS.md). We ruled out n-best input because every seat would have to be retrained.

## 6. Synthetic data for unseen apps, built from the public catalog only

Eleven apps exist only in the public test. The c4 and c5 pipelines in `datagen/` generate environments and requests for them using **only the tool catalog**. They never read public samples, states or audio. Every sample is solved twice by the teacher and kept only if both runs give the same state hash, it passes the judge and QC, and it still matches when replayed twice.

| Data | Result |
|---|---|
| c4 | Unseen-app validation went from 77.4 to 91.3. Public went from 64.70 to 67.23. |
| c5 | Second generation, adding search-first tasks, multi-turn tasks, ASR-corrupted entities and self-corrections. Public went from 68.40 to 70.03. The same step also dropped the "Tính:" notes, so the gain is not attributable to c5 alone. |
| `synth/`, 27 hand-written apps unrelated to public | 56.69 against 58.02. Rejected. |
| Renaming app namespaces during training | −1.1 on unseen apps. Rejected. |

## 7. One configuration file for local runs and Docker

`configs/release.sh` is sourced by `serve.sh`, by `run_shards.sh` and, through `docker/flags.sh`, by the image. `scripts/infer/docker_local.sh` runs `lifemate.docker_predict` with the same variables. A local score therefore describes the submitted image. The image was verified by a re-run that scored 70.15 against the 70.03 submitted.

## 8. Resumable, Hugging Face backed training driver

Free molab sandboxes die every few hours. `colab/p1_repro.sh`:
- pushes checkpoints to Hugging Face every 4 minutes,
- packs the many small kit files into one tar to avoid HTTP 429 errors,
- downloads an artifact instead of rebuilding it whenever it already exists.

Rerunning the same command resumes from where it stopped. Training and vLLM never share a sandbox: when they ran together on 14/11, 2 of 3 sandboxes died within 30 minutes.

## 9. Validation gates written before each run

Each experiment's pass threshold is written down before it runs. Adapters that saw the validation ids are measured through NOVAL twins, trained without those ids. V-seen uses ASR transcripts from an ASR that never heard that audio. V-new is a holdout of the synthetic unseen-app data.

The protocol did not fully transfer to the leaderboard. A validation gain of +1.13 came with −0.32 public, and some runs that failed their gate still gained public points. This is the main lesson recorded in [COMPETITION_LESSONS.md](COMPETITION_LESSONS.md).
