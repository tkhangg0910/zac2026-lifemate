# Bản ens5nr (public 68.40, nộp 15/11/2026; gốc: repo Datyth/ZaloAI-Challenge-lifemate @6ef76e0, MIT):
#   Gipformer ASR final train nhiễu gip_final_r42 (SEED=42 NOISE=1 colab/p1_repro.sh asrfinal) trên CPU, hotword TẮT
#   -> Qwen3.5-4B (--language-model-only, non-thinking, greedy, max_tokens 640, member cn* có ghi chú `Tính:`) + 5 LoRA r16 trong vLLM
#   -> bỏ phiếu từng bước (luật flat) trên ToolEnv duy nhất của mẫu; ghế đầu (LEAD, phá hoà) = adapter cn ở thư mục llm-lora-p1.
#
# Single source of the model and agent settings. scripts/infer/{serve,run_shards}.sh and docker/flags.sh source it, so local
# evaluation and the Docker image run the same configuration. Paths are not set here: each caller knows its own layout.

# Fine-tuned checkpoints: outputs/release/$RELEASE_NAME/ locally (scripts/setup/get_checkpoint.sh or scripts/train/build_release.sh),
# /code/models/ in the Docker image. One folder per checkpoint:
RELEASE_NAME=lifemate-final
RELEASE_HF_REPO=hugebenevolence/lifemate-final
ASR_DIRNAME=asr-gipformer                # Gipformer ONNX (encoder, decoder, joiner, tokens.txt)
LORA_NAME=lifemate                       # served model id of the main adapter
LORA_DIRNAME=llm-lora-p1                 # ghế LEAD: chứa adapter cn (HF llm-lora-cn), prompt E1P

# Step-level vote: "served:orchestration,..." with the main adapter first (it breaks ties). Empty = the main adapter alone.
# ens5nr: LEAD cn (E1P) + cn2 (E1P) + cn3 (E1D) + e1 (E1) + dx (E1P). Biến môi trường ENSEMBLE ghi đè (ENSEMBLE="" = 1 adapter),
# colab/p1_repro.sh dùng cách này khi đo một member.
ENSEMBLE=${ENSEMBLE-"lifemate:E1P,lifemate_cn2:E1P,lifemate_cn3:E1D,lifemate_e1:E1,lifemate_dx:E1P"}

# Adapters the vLLM server loads, as served_name=folder (folder under the checkpoint root of the caller).
LORA_ADAPTERS=("$LORA_NAME=$LORA_DIRNAME")
if [ -n "$ENSEMBLE" ]; then LORA_ADAPTERS+=("lifemate_cn2=llm-lora-cn2" "lifemate_cn3=llm-lora-cn3" "lifemate_e1=llm-lora-e1" "lifemate_dx=llm-lora-dx"); fi

# vLLM: text layers only, Qwen3.5 tool and reasoning parsers, 16k context, seeded. Prefix caching stays on (two single-stream
# runs of 50 val samples: 0/50 rows differ with it, 2/50 without). Every adapter stays resident (--max-loras), so a vote
# queries all of them in one step.
VLLM_MODEL_FLAGS=(--language-model-only --max-model-len 16384 --seed 42
                  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3)
VLLM_LORA_FLAGS=(--enable-lora --max-lora-rank 32 --max-loras "${#LORA_ADAPTERS[@]}")

# Requests (lifemate.llm): Qwen3.5's template takes one leading system message; non-thinking replies.
export LIFEMATE_MERGE_SYSTEM=1
export LIFEMATE_LLM_EXTRA='{"chat_template_kwargs": {"enable_thinking": false}}'

# Agent loop. `lifemate.cli evaluate|submit` takes AGENT_FLAGS; lifemate.docker_predict reads the LIFEMATE_* variables that
# docker/flags.sh exports from the same values (ASR text is always lower-cased and identical calls are never repeated there).
AGENT_ORCHESTRATION=E1P                  # prompt of the main adapter (E1P = E1 + weekday calendar + app names + recovery hints)
AGENT_RETRY_CAP=2                        # block a read tool after it came back empty twice
AGENT_MAX_TURNS=10
AGENT_FLAGS=(--orchestration "$AGENT_ORCHESTRATION" --asr-lowercase --dedup-calls --retry-cap "$AGENT_RETRY_CAP" --max-turns "$AGENT_MAX_TURNS")
if [ -n "$ENSEMBLE" ]; then AGENT_FLAGS+=(--ensemble "$ENSEMBLE"); fi
