# Command-line interfaces

The project exposes no HTTP API of its own. The agent talks to a local vLLM server over its OpenAI-compatible `/v1/chat/completions` endpoint, and `LocalChat` refuses any URL that is not loopback. Its public interfaces are the three described below.

## 1. `python -m lifemate.docker_predict`: submission entry point

```
python -m lifemate.docker_predict [--data /data] [--out /result] [--llm-url URL] [--model NAME]
                                  [--asr-dir DIR] [--deadline 27] [--max-turns 10] [--limit N]
```

| Option | Default | Notes |
|---|---|---|
| `--data` | `/data` | Must hold exactly one split folder, located by its `<split>_tools_catalog.json` |
| `--out` | `/result` | Writes `submission.jsonl` and `logs/` |
| `--llm-url` | `$LIFEMATE_LLM_URL` or `http://127.0.0.1:8000/v1/chat/completions` | Must be loopback |
| `--model` | `$LIFEMATE_SERVED_MODEL` or `lifemate` | Served name of the lead adapter |
| `--asr-dir` | `$LIFEMATE_ASR_DIR` | Gipformer ONNX folder |
| `--deadline` | `$LIFEMATE_DEADLINE` or 27 | Seconds per sample, ASR included |
| `--limit` | none | First N samples, for smoke tests |

Environment variables, exported by `docker/flags.sh` from `configs/release.sh`:

| Variable | Release value | Effect |
|---|---|---|
| `LIFEMATE_ENSEMBLE` | `lifemate:E1P,lifemate_cz2:E1P,lifemate_cz3:E1D,lifemate_e1:E1,lifemate_dx:E1P` | Voting members, `served:orchestration`. The first member breaks ties. Empty means a single adapter. |
| `LIFEMATE_ORCHESTRATION` | `E1P` | Prompt of the lead adapter |
| `LIFEMATE_RETRY_CAP` | `2` | Blocks a read tool after it returned empty this many times |
| `LIFEMATE_MAX_TURNS` | `10` | Maximum agent turns |
| `LIFEMATE_ASR_THREADS` | `8` | CPU threads for sherpa-onnx |
| `LIFEMATE_MERGE_SYSTEM` | `1` | Folds all system messages into one, as the Qwen3.5 template requires |
| `LIFEMATE_LLM_EXTRA` | `{"chat_template_kwargs": {"enable_thinking": false}}` | Extra request fields |
| `LIFEMATE_VOTE` | unset, meaning `flat` | `2stage` votes on the tool name first. This was rejected. |
| `LIFEMATE_HOTWORDS_SCORE` | unset, meaning off | Context hotword boosting for the ASR. This was rejected. |

Output row:

```json
{"id": "<sample id>", "tool_calls": [{"name": "calendar.create_event", "arguments": {"...": "..."}}], "state_hash": "<state hash>", "time": 3412}
```

Errors:
- A sample that fails, for example by timing out or raising, still gets a row with the calls already executed and the hash of the resulting state.
- The file is flushed after every row.

## 2. `python -m lifemate.cli`: development CLI

| Command | Purpose |
|---|---|
| `inspect` | Print the sample count of each split and whether CUDA is available |
| `smoke`, `evaluate`, `submit` | Run the agent on a split. `evaluate` defaults to `train`, `submit` defaults to `public_test` and writes `result/submission.jsonl` |
| `trace --sample-id ID --run-dir DIR` | Print every logged event of one sample: ASR, LLM turns, tool events, termination |
| `validate-submission --file F [--split S] [--allow-partial]` | Replay a submission through ToolEnv and check its hashes |

Main options of `smoke`, `evaluate` and `submit`:

| Option | Meaning |
|---|---|
| `--split {train,public_test}`, `--sample-id`, `--sample-ids FILE`, `--limit N` | Which samples to run |
| `--transcript-source {asr,cached-asr,train-reference}`, `--transcripts-jsonl` | Run live ASR, read a cache, or use gold text |
| `--orchestration {E1,E1D,E1P}`, `--ensemble served:orch,...` | Prompt and voting members |
| `--retry-cap N`, `--dedup-calls`, `--asr-lowercase`, `--max-turns N`, `--deadline S` | Agent guards and limits. The release uses retry cap 2, dedup, lowercase and 10 turns. |
| `--llm-served-model`, `--adapter-dir` | Target a specific LoRA on the server |
| `--allow-failures` | Keep running past individual sample failures, and log them |

`scripts/infer/run_shards.sh` calls `evaluate` and `submit` with the release `AGENT_FLAGS` taken from `configs/release.sh`.

## 3. `colab/p1_repro.sh <step>...`: training and evaluation driver

| Step | Key variables | Produces |
|---|---|---|
| `data` | none | `outputs/sft/data_full_p1`: E1P trajectories, recovery ×2 |
| `train` | none | Lead adapter `llm-lora-p1` |
| `member` | `M`, `ORCH`, `REC`, `SEED`, `BASE`, `EXTRA`, `NOVAL` | Adapter `llm-lora-<M>` |
| `asr` | none | Gipformer fine-tune, exported to ONNX |
| `asrfinal` | `SEED`, `NOISE`, `NP`, `NSNR` | Final ASR `gip_final_r<SEED>` and its transcript cache |
| `predict` | `NAME`, `LEAD`, `ENS`, `ASR_SRC`, `SPLIT` | `outputs/pub_<NAME>`, validated and uploaded to the HF folder `submissions/<NAME>` |
| `val` | `M`, `ENS`, `VSEEN`, `VTAG` | V-seen and V-new scores, printed as `VAL ...` |
| `vasr` | `ASRC`, `VTAG`, `M`, `ENS` | V-seen on cached held-out ASR transcripts |

Global variables:
- `W` is the work directory. The default is `/marimo`.
- `HFR` is the Hugging Face repo. The default is `tkhangg0910/lifemate-p1-repro`.
- `HF_TOKEN` is required. Upload steps need write access to `HFR`.
