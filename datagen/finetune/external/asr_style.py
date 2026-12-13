"""Bản sao kiểu ASR của data train (tier C1 trong E2E_SPLICE_SOUP_REPORT.md): chỉ đổi lời user sang dạng
transcript ASR: chữ thường, bỏ dấu câu, số đọc thành chữ, điện thoại đọc từng số, email đọc kiểu spoken_email.
System, assistant, tool, tham số tool call giữ nguyên. Hàng mới có id thêm ":asr"; ghi ra <tên>_asr.jsonl cạnh file gốc.

    python -X utf8 external/asr_style.py ../baseline/splits/train_sft.jsonl data/distill/distill_full_qc.jsonl ...
    python -X utf8 external/asr_style.py --out-dir data/distill ../baseline/splits/train_sft.jsonl

Nhận cả mẫu dạng ZAIC (audio_text + history) lẫn hàng hội thoại dựng sẵn (messages). Hàng có lang khác "vi" bỏ qua.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "baseline"))
from src.normaliser import spoken_email  # noqa: E402
from src.textnorm import read_digits, read_int, tn  # noqa: E402

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
CODE = re.compile(r"\b([^\W\d_]+)(\d{2,})\b")  # mã chữ + từ 2 chữ số: rv183, ron95
PHONE = re.compile(r"(?<![\w.])0\d{2,3}(?:[ .]?\d){6,8}(?![\w])")  # 0 đầu, 9-11 chữ số, có thể cách bằng dấu chấm/cách


def say_email(m: re.Match) -> str:
    """Ngược của spoken_email: "mai.anh14@example.test" -> "mai chấm anh mười bốn a còng example chấm test"."""
    s = m.group(0).replace("@", " a còng ").replace(".", " chấm ").replace("_", " gạch dưới ").replace("-", " gạch ngang ")
    s = re.sub(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])", " ", s)
    return " " + re.sub(r"\d+", lambda d: read_int(int(d.group(0))), s) + " "


def asr(text: str, rng: random.Random | None = None) -> str:
    """rng: có thì mỗi mã chữ-số đọc từng chữ số với xác suất 0.5 (rv183 -> rv một tám ba), như người hay đọc."""
    t = unicodedata.normalize("NFC", text).lower()
    t = EMAIL.sub(say_email, t)
    if rng is not None:
        t = CODE.sub(lambda m: f"{m.group(1)} {read_digits(m.group(2))}" if rng.random() < 0.5 else m.group(0), t)
    t = PHONE.sub(lambda m: " " + read_digits(re.sub(r"\D", "", m.group(0))) + " ", t)
    t = tn(t)  # giờ, ngày, %, tiền, số thập phân, mã chữ-số (ron95 -> ron chín mươi lăm)
    return " ".join(re.sub(r"[^\w\s]|_", " ", t).split())


def convert(row: dict) -> dict:
    r = json.loads(json.dumps(row, ensure_ascii=False))
    r["id"] = f"{row['id']}:asr"
    rng = random.Random(row["id"])
    if "messages" in r:
        for m in r["messages"]:
            if m["role"] == "user" and isinstance(m.get("content"), str):
                m["content"] = asr(m["content"], rng)
    else:
        r["audio_text"] = asr(r["audio_text"], rng)
        for h in r.get("history", []):
            if h["role"] == "user" and h.get("audio_text"):
                h["audio_text"] = asr(h["audio_text"], rng)
    return r


def user_texts(row: dict) -> list[str]:
    if "messages" in row:
        return [m["content"] for m in row["messages"] if m["role"] == "user"]
    return [h["audio_text"] for h in row.get("history", []) if h["role"] == "user"] + [row["audio_text"]]


def self_check():
    cases = {
        "Đặt báo thức lúc 7:30 sáng mai nhé.": "đặt báo thức lúc bảy giờ ba mươi sáng mai nhé",
        "Chuyển 126.000.000 đồng cho anh Nam.": "chuyển một trăm hai mươi sáu triệu đồng cho anh nam",
        "Gọi số 0912 345 678 giúp tôi!": "gọi số không chín một hai ba bốn năm sáu bảy tám giúp tôi",
        "Gửi mail cho mai.anh14@example.test nha.": "gửi mail cho mai chấm anh mười bốn a còng example chấm test nha",
        "Đổ xăng RON95, 1,5 lít.": "đổ xăng ron chín mươi lăm một phẩy năm lít",
        "Hủy đơn RV183 đi em?": "hủy đơn rv một trăm tám mươi ba đi em",
        "Hẹn ngày 15/11/2026 lúc 9h.": "hẹn ngày mười lăm tháng mười một năm hai nghìn không trăm hai mươi sáu lúc chín giờ",
        "Pin còn 70% thôi…": "pin còn bảy mươi phần trăm thôi",
        "Mở kênh VTV3, check-in giùm chị: phòng 8A3.": "mở kênh vtv ba check in giùm chị phòng tám a ba",
        "Ghi chú: mua 2 kg cam, 25 quả trứng.": "ghi chú mua hai kg cam hai mươi lăm quả trứng",
    }
    for src, want in cases.items():
        got = asr(src)
        assert got == want, f"{src!r}: {got!r} != {want!r}"
    class Always(random.Random):
        def random(self):
            return 0.0
    assert asr("Hủy đơn RV183, giấy A4.", Always()) == "hủy đơn rv một tám ba giấy a bốn"
    e = "mai.anh14@example.test"
    assert spoken_email(asr(e)) == e  # khớp quy ước email đọc bằng lời mà baseline đã ghép lại được
    row = {"id": "x", "messages": [{"role": "system", "content": "Hệ thống 1."}, {"role": "user", "content": "Bật 2 đèn."},
                                   {"role": "assistant", "content": "", "tool_calls": [{"arguments": {"n": "2"}}]}]}
    out = convert(row)
    assert out["id"] == "x:asr" and out["messages"][1]["content"] == "bật hai đèn"
    assert out["messages"][0] == row["messages"][0] and out["messages"][2] == row["messages"][2]
    assert row["messages"][1]["content"] == "Bật 2 đèn."  # bản gốc không bị sửa


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="*")
    ap.add_argument("--out-dir", help="mặc định cạnh file gốc")
    ap.add_argument("--show", type=int, default=10, help="in ngẫu nhiên N lời user trước/sau")
    a = ap.parse_args(argv)
    self_check()
    print("self-check OK")
    pairs = []
    for p in map(Path, a.inputs):
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        keep = [r for r in rows if r.get("lang", "vi") == "vi"]
        out_rows = [convert(r) for r in keep]
        out = Path(a.out_dir or p.parent) / f"{p.stem}_asr.jsonl"
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")
        before = [t for r in keep for t in user_texts(r)]
        after = [t for r in out_rows for t in user_texts(r)]
        changed = sum(b != c for b, c in zip(before, after))
        print(f"{p} -> {out}: {len(out_rows)}/{len(rows)} hàng, {len(before)} lời user, {changed} đổi")
        pairs += [(b, c) for b, c in zip(before, after) if re.search(r"\d", b)] or list(zip(before, after))
    for b, c in random.Random(0).sample(pairs, min(a.show, len(pairs))):
        print(f"- {b}\n+ {c}")


if __name__ == "__main__":
    main()
