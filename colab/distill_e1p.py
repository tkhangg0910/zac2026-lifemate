"""Đổi data distill/askread của team (định dạng TRAIN, có label.tool_results) thành quỹ đạo E1P y như prepare_agent_sft của
Datyth, để train thêm một adapter cho bỏ phiếu. Không cần ToolEnv: quan sát lấy từ tool_results đã lưu (đã QC lúc distill).
Mỗi mẫu 2 bản: gold và bản kiểu ASR (lượt hiện tại: file *_asr của team; lượt lịch sử có audio TRAIN: transcript Gipformer gốc).
  python -X utf8 colab/distill_e1p.py <repo Datyth> <thư mục TRAIN> <asr_outputs.jsonl> <out.jsonl> <gold.jsonl::asr.jsonl>...
ORCH=E1D để đổi prompt. Catalog = public + train (app chung giống hệt), để giữ tool của 11 app chỉ có ở public (data c4);
chỉ đọc catalog public, không đọc mẫu hay env public.
"""
import os
import json
import sys
from collections import Counter
from pathlib import Path

repo, root, cache, out, *pairs = sys.argv[1:]
sys.path.insert(0, str(Path(repo) / "src"))
from lifemate.agent import HISTORY_GUIDANCE as GUIDANCE, _tool_defs, prompt_for, user_message  # noqa: E402
from lifemate.context import normalize_asr  # noqa: E402
from lifemate.data import catalog, installed_tools  # noqa: E402
from lifemate.history import structured_history  # noqa: E402

specs = {**catalog(Path(root), "public_test"), **catalog(Path(root), "train")}
ORCH = os.environ.get("ORCH", "E1P")
hist_asr = {}
for line in open(cache, encoding="utf-8"):
    r = json.loads(line)
    hist_asr[r["audio"]] = normalize_asr(r["raw_transcript"])


def row(item, request, hist_text):
    available = installed_tools(item, specs)
    names = {t["name"] for t in available}
    structured, _ = structured_history(item["history"], hist_text, {s["name"]: s.get("kind", "unknown") for s in available})
    msgs = [{"role": "system", "content": prompt_for(ORCH)},
            {"role": "system", "content": GUIDANCE + "\n" + json.dumps(structured, ensure_ascii=False)},
            user_message(item, request, ORCH, available)]
    calls, results = item["label"]["tool_calls"], item["label"]["tool_results"]
    assert len(calls) == len(results)
    for call, res in zip(calls, results):
        if call["name"] not in names:
            raise ValueError(f"tool không cài: {call['name']}")
        alias = call["name"].replace(".", "__")
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": alias, "arguments": call["arguments"]}}]})
        msgs.append({"role": "tool", "name": alias, "content": json.dumps(res, ensure_ascii=False)})
    msgs.append({"role": "assistant", "content": " "})
    return {"messages": msgs, "tools": _tool_defs(available)}


cnt, n = Counter(), 0
with open(out, "w", encoding="utf-8") as f:
    for pair in pairs:
        gold_p, asr_p = pair.split("::", 1) if "::" in pair else (pair, None)
        gold = [json.loads(l) for l in open(gold_p, encoding="utf-8")]
        asr = {r["id"].removesuffix(":asr"): r for r in map(json.loads, open(asr_p, encoding="utf-8"))} if asr_p else {}
        for item in gold:
            gt = {t["audio"]: t["audio_text"] for t in item["history"] if t.get("role") == "user" and "audio" in t}
            variants = [("gold", item["audio_text"], lambda a, gt=gt: gt[a])]
            if item["id"] in asr:
                variants.append(("asr", asr[item["id"]]["audio_text"], lambda a, gt=gt: hist_asr.get(a, gt[a].lower())))
            for v, req, ht in variants:
                try:
                    r = row(item, req, ht)
                except (ValueError, KeyError) as e:
                    cnt[f"bỏ {type(e).__name__}"] += 1
                    continue
                f.write(json.dumps({"sample_id": item["id"], "variant": v, "renamed": {}, **r}, ensure_ascii=False) + "\n")
                cnt[v] += 1
                n += 1
            cnt[(item.get("distill") or {}).get("klass")] += 1
print(n, dict(cnt))
