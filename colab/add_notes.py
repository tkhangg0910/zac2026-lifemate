"""Hướng 2 vòng 7, bước 3: chèn ghi chú `Tính: ...` vào data SFT đã dựng (data_full_vc / cx / cx2 / cx3).
    python -X utf8 add_notes.py <train.jsonl nguồn> <notes.jsonl> <train.jsonl đích>

notes.jsonl: {"id", "k", "call": call gold thứ k (null = lượt dừng), "note"}. Ghi chú thành `content` của đúng lượt assistant
gọi call đó (cùng lượt, trước call; template Qwen in content rồi <tool_call>, cả hai nằm trong span có loss của
train_agent_sft.py). Tìm lượt theo tên tool (bỏ tiền tố app, vì --rename-apps đổi tên app) + tham số, nên dòng recovery
(có lượt train=false chèn thêm) cũng khớp; lượt train=false không bao giờ nhận ghi chú. Mọi bản của mẫu (gold, asr, recovery)
đều được chèn; dòng khác giữ nguyên từng byte; số dòng không đổi.
"""
import json
import sys
from collections import Counter


def apply(row: dict, notes: list[dict]) -> int:
    done = 0
    assistants = [m for m in row["messages"] if m["role"] == "assistant" and m.get("train", True) is not False]
    for n in notes:
        if n["call"] is None:
            hits = [m for m in assistants if not m.get("tool_calls")][-1:]
        else:
            tool = n["call"]["name"].split(".", 1)[1]
            hits = [m for m in assistants if len(m.get("tool_calls") or []) == 1
                    and m["tool_calls"][0]["function"]["name"].split("__", 1)[-1] == tool
                    and m["tool_calls"][0]["function"]["arguments"] == n["call"]["arguments"]][:1]
        for m in hits:
            m["content"] = n["note"]
            done += 1
    return done


def main(src: str, notes_path: str, dst: str) -> None:
    notes: dict[str, list[dict]] = {}
    for line in open(notes_path, encoding="utf-8"):
        n = json.loads(line)
        notes.setdefault(n["id"], []).append(n)
    c = Counter()
    noted = Counter()
    with open(src, encoding="utf-8") as fi, open(dst, "w", encoding="utf-8", newline="\n") as fo:
        for line in fi:
            c["rows"] += 1
            row = json.loads(line)
            sid = row.get("sample_id")
            if sid in notes:
                got = apply(row, notes[sid])
                c["notes_inserted"] += got
                c["rows_missed"] += got < len(notes[sid])
                if got:
                    noted[(sid, row.get("variant"))] += 1
                    c["rows_changed"] += 1
                    line = json.dumps(row, ensure_ascii=False) + "\n"
            fo.write(line if line.endswith("\n") else line + "\n")
    ids = {s for s, _ in noted}
    both = sum(1 for s in ids if (s, "gold") in noted and (s, "asr") in noted)
    print(json.dumps({**c, "samples_noted": len(ids), "samples_gold_and_asr": both, "samples_in_notes": len(notes)}))


def _selftest() -> None:
    call = {"name": "calendar.update_event", "arguments": {"event_id": "e1", "start": "x"}}
    tc = lambda name, args: {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]}
    row = {"messages": [{"role": "user", "content": "u"}, {**tc("my_calendar__update_event", {"event_id": "e1", "start": "y"}), "train": False},
                        tc("my_calendar__update_event", call["arguments"]), {"role": "assistant", "content": " "}]}
    assert apply(row, [{"call": call, "note": "Tính: a = b"}, {"call": None, "note": "Tính: c = không làm"}]) == 2
    assert row["messages"][1]["content"] == "" and row["messages"][2]["content"] == "Tính: a = b" and row["messages"][3]["content"] == "Tính: c = không làm"


_selftest()
if __name__ == "__main__":
    main(*sys.argv[1:4])
