# Architecture

## Overview

```
audio (current + history)
   │  Gipformer RNN-T 68M, sherpa-onnx, CPU, modified beam search
   ▼
lower-cased transcript ──► request message built by orchestration E1 / E1D / E1P
                                   │
              ┌────────────────────┴────────────────────┐
              │ agent loop (lifemate.agent.execute)     │
              │  ≤ 10 turns, deadline 27 s per sample   │
              │                                         │
              │  EnsembleChat: 5 LoRA adapters asked    │
              │  in parallel on vLLM → vote → 1 proposal│
              │                ▼                        │
              │  guards: schema, x-ref IDs, dedup,      │
              │  retry cap  ──reject──► error to model  │
              │                ▼ accept                 │
              │  ToolEnv.call (one env per sample)      │
              └────────────────────┬────────────────────┘
                                   ▼
             submission.jsonl: id, tool_calls, state_hash, time (ms)
```

## Components

### ASR: `src/lifemate/asr.py`
- `GipformerASR` loads an ONNX Gipformer checkpoint: encoder, decoder, joiner and `tokens.txt`.
- It decodes with sherpa-onnx on CPU, so the GPU stays free for vLLM.
- The release checkpoint is `gip_final_r42`. It was fine-tuned on all TRAIN audio with noise augmentation: babble, coloured noise and hum at probability 0.6, SNR 3 to 25 dB, and reverb at 0.2.
- Context hotwords are supported through `LIFEMATE_HOTWORDS_SCORE`, but they are off in the release.

### Request building: `src/lifemate/agent.py`, `context.py`, `history.py`
- `history.structured_history` turns the visible history into a read-only, chronological record. It also collects every ID the history exposes, so the guards can check where an ID came from.
- `context.date_reference` adds a weekday table: yesterday to 13 days ahead, plus the ranges of this week and next week. A 4B model often places "thứ ba tuần sau", next Tuesday, on the wrong day, and the table removes that arithmetic.
- The three orchestrations build on each other:

  | Orchestration | Content |
  |---|---|
  | `E1` | Rules, structured history, the request and its context |
  | `E1D` | `E1` plus the weekday table |
  | `E1P` | `E1D` plus the Vietnamese name and description of every installed app, and generic hints for empty searches |

  Training data and inference must use the same orchestration. Each adapter is trained with one orchestration and is served with that same one.

### Agent loop: `lifemate.agent.execute`
- The model proposes one call per turn. Each proposal passes these guards before it can run:
  1. **Schema:** the arguments must pass `env.validate`.
  2. **ID provenance:** every `x-ref` ID must appear in an earlier tool result or in the history. This blocks fabricated IDs.
  3. **Dedup:** an identical `(name, arguments)` call never runs twice.
  4. **Retry cap:** a read tool that came back empty twice is blocked.
- A rejected call goes back to the model as an error message. It never runs, so it never reaches the scored call list. This matters because the scorer counts every executed call.

### Step-level ensemble: `src/lifemate/ensemble.py`
- `EnsembleChat` has the same interface as `LocalChat`.
- At every turn, each member sees the same trajectory, rendered with its own orchestration.
- All members are queried in parallel against one vLLM server, which keeps every LoRA resident (`--max-loras 5`).
- A proposal is reduced to an ordered list of `(tool, canonical arguments)`, or `STOP`. With the `flat` rule the most common proposal wins, and ties go to the first member, the lead.
- Only the winning proposal runs, so the ToolEnv sees a single trajectory. The rules allow only one ToolEnv per sample.

| Seat | Adapter | Orchestration | Training data |
|---|---|---|---|
| 1, lead | `cz` | E1P | full TRAIN + val, 2 transcript versions, recovery ×2, + c4 + c5 synthetic |
| 2 | `cz2` | E1P | `dx` data + c4 + c5 |
| 3 | `cz3` | E1D | `d1` data, E1D + recovery, + c4 + c5 |
| 4 | `e1` | E1 | full TRAIN in E1 format |
| 5 | `dx` | E1P | p1 data + 2420 distilled and ask/read rows |

Parameter count: 4.66B for the Qwen3.5-4B language part, plus 5 × 0.032B for the LoRAs, gives **4.82B**. The ASR adds another 0.068B.

### LLM client: `src/lifemate/llm.py`
- `LocalChat` refuses any URL that is not loopback, so the predictor cannot reach the network by mistake.
- `merge_system` folds all system messages into one leading message, because the Qwen3.5 chat template rejects any other layout. The same function runs when SFT rows are built, which keeps the training and inference prompts byte-identical.
- Requests ask for non-thinking replies, greedy decoding and `max_tokens` 640.

### ToolEnv bridge and validation: `toolenv.py`, `submission.py`
- `new_env` imports `zaic_tools` from the split folder of the organizers' kit, never from a copy. It refuses to mix two splits in one process.
- `validate_file` replays a submission through the official ToolEnv and checks each state hash.

### Docker predictor: `src/lifemate/docker_predict.py`
- It finds the split by looking for the `<split>_tools_catalog.json` file under `/data`.
- It runs the samples in file order and times each one from before its audio is read.
- It flushes `submission.jsonl` after every line, so an interrupted run keeps every finished sample.
- A sample that fails still gets a line, with the calls already made and the hash of that state.

## Configuration flow

```
configs/release.sh ──► scripts/infer/serve.sh, run_shards.sh   (local)
                   └─► docker/flags.sh ──► docker/predict.sh   (image)
```

`release.sh` defines:
- the adapter set and the `ENSEMBLE` string,
- the vLLM flags,
- the agent flags: orchestration, retry cap, maximum turns.

Local runs and the image read the same file, so a local score always corresponds to what the image does. Setting `ENSEMBLE=""` in the environment serves the lead adapter alone, which is how a single member is measured.

## Training side

- **Agent SFT** (`scripts/train/train_agent_sft.py`): one whole trajectory is one training example. The loss covers every assistant turn, and the LM head runs only from the first assistant token on. Before training starts, the script checks that the prefix of every assistant turn matches what inference sends.
- **ASR** (`scripts/train/train_gipformer.py`): an icefall-style fine-tune with numeric label normalization, a `--seed` option and noise options. Checkpoints are exported to ONNX by `export_gipformer.sh`.
- **Orchestration driver** (`colab/p1_repro.sh`): every step uploads its artifacts to the Hugging Face repo and checks for them before redoing work. A molab sandbox can die at any time, so rerunning the same command resumes where it stopped.
- **Synthetic data** (`datagen/`): a DeepSeek teacher writes requests and solves them twice on the ToolEnv. Samples are kept only if both solutions give the same state hash, pass mechanical and LLM-judge filters, survive QC, and still match when replayed twice. See [datagen/README.md](../datagen/README.md).
