# Testing

## Run

```bash
PYTHONPATH="src:." python -m unittest discover -s tests -v        # on Windows, use PYTHONPATH="src;."
# or, with the test extra installed:
uv pip install -e ".[test]" && pytest -q
```

The suite needs no GPU, no model and no network. It runs 21 tests in under a second. Five of them need the organizers' kit in `data/train+public_test/` and are skipped without it.

## What is covered

`tests/test_core.py` covers the agent's safety properties with a scripted LLM (`ScriptedLLM`, `ResponsesLLM`) and an in-memory environment (`MemoryEnv`):

| Area | Tests |
|---|---|
| Call guards | A fabricated or unobserved reference ID is never executed. An ID obtained from a read is executed. A malformed call is never executed. An identical call runs once. The retry cap blocks a search that keeps returning empty. A rejected proposal is not recorded. |
| Prompting | An E1P request carries the weekday table and the app names. An unknown orchestration is rejected. A city from the profile that the user did not say is not passed to the weather tool. A calculation note before a call is kept, and the call still runs. |
| History | Structured history keeps verification status and chronological order. ToolEnv outcomes are classified correctly. |
| Kit integration, needs data | Loader and path guard. ToolEnv call order and state hash. A submission replays to its exact hash. |
| Utilities | ASR error counts. Parameter count from safetensors metadata. The LLM client accepts only loopback URLs. |

`tests/test_scripts.py` covers detection of validation ids through shared history audio, so that no leakage reaches training data. It also checks that shard directory matching never picks up the shards of another run with a similar name.

## Strategy

- Unit tests guard **invariants that must never break**: no unexecuted or invented call reaches the scored list, and prompt features stay identical between training and inference. Model quality is not unit-tested.
- Model quality is measured with the validation protocol in [usage.md](usage.md#4-validate-a-change). That means V-seen on 200 frozen TRAIN ids, V-new on the synthetic unseen-app holdout, and NOVAL twin adapters, with thresholds fixed before each run.
- End-to-end checks run on every prediction. `p1_repro.sh predict` asserts the row count and unique ids, then runs the organizers' `zaic_tools --validate`. `docker/build.sh test` runs the built image offline on `public_test`.
- `src/lifemate/ensemble.py` has an assert-based `_selftest()` for the vote rules.

No coverage tooling is configured.
