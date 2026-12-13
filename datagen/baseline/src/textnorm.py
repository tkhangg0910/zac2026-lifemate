"""Chuẩn hoá text tiếng Việt để tính WER và so slot (eval-metric 1.1). Cùng một hàm cho cả ref và hyp.

normalize(text, mode):
  raw    NFC + lowercase + gộp khoảng trắng (WER raw)
  full   raw + TN số -> chữ + bỏ dấu câu + chuẩn vị trí dấu thanh + bảng từ tiếng Anh xen (WER chính)
  clean  full + bỏ từ đệm (ờ, à, ừm...) (WER-clean)
  nodiac full + bỏ dấu thanh, giữ ă â ê ô ơ ư đ (WER không dấu)
"""
from __future__ import annotations

import re
import unicodedata

DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
GROUPS = ["", "nghìn", "triệu", "tỷ"]
TONE_MARKS = {"̀", "́", "̃", "̉", "̣"}
VOWELS = "aăâeêioôơuưy"
MOD_VOWELS = "ăâêôơư"
FILLERS = {"ờ", "à", "ừm", "ưm", "ừ", "ơ", "hừm", "ừa"}

# Bảng đồng nhất (cụm -> dạng chuẩn), áp dụng sau khi bỏ dấu câu; thêm dần khi gặp lỗi mới
EQUIV = {
    "email": ["i meo", "i mêu", "i mai", "imel", "e mail", "ê meo", "imeo"],
    "mail": ["meo", "mêu"],
    "zalo": ["da lô", "za lô", "gia lô", "zá lô"],
    "grab": ["gờ ráp", "gráp", "grap", "gờ rab"],
    "ok": ["oke", "okê", "ô kê", "okay", "ôkê", "ô kê ê"],
    "sms": ["ét em ét", "ét mờ ét", "es em es"],
    "check": ["chếch", "séc", "chéc"],
    "voucher": ["vâu chơ", "vau chơ", "vô chơ", "vao chơ"],
    "meeting": ["mít tinh", "mít ting", "mi ting"],
    "file": ["phai", "fai"],
    "wifi": ["wi fi", "goai phai", "oai phai", "quai phai"],
    "tv": ["ti vi", "tivi"],
    "nghìn": ["ngàn"],
    "tỷ": ["tỉ"],
}
_EQUIV_RE = [(re.compile(r"(?<!\S)" + re.escape(v) + r"(?!\S)"), k)
             for k, vs in EQUIV.items() for v in sorted(vs, key=len, reverse=True)]


# ---------------------------------------------------------------- số -> chữ

def _read_triple(n: int, full: bool) -> list[str]:
    h, t, u = n // 100, n // 10 % 10, n % 10
    out = []
    if full or h:
        out += [DIGITS[h], "trăm"]
    if t == 0:
        if u:
            if full or h:
                out.append("linh")
            out.append(DIGITS[u])
    elif t == 1:
        out.append("mười")
        if u:
            out.append("lăm" if u == 5 else DIGITS[u])
    else:
        out += [DIGITS[t], "mươi"]
        if u:
            out.append({1: "mốt", 5: "lăm"}.get(u, DIGITS[u]))
    return out


def read_int(n: int) -> str:
    """Đọc số nguyên kiểu chuẩn: 1005 -> 'một nghìn không trăm linh năm', 21 -> 'hai mươi mốt'."""
    if n < 0:
        return "âm " + read_int(-n)
    if n < 10:
        return DIGITS[n]
    groups = []
    while n:
        groups.append(n % 1000)
        n //= 1000
    out = []
    for i in range(len(groups) - 1, -1, -1):
        g = groups[i]
        if g == 0:
            continue
        out += _read_triple(g, full=i < len(groups) - 1)
        unit = GROUPS[i % 4] if i < 4 else GROUPS[i % 3 + 1]
        if unit:
            out.append(unit)
    return " ".join(out)


def read_digits(s: str) -> str:
    return " ".join(DIGITS[int(c)] for c in s)


def read_number(s: str) -> str:
    """'1.000.000' / '1,5' / '0912345678' -> chữ. Chuỗi bắt đầu bằng 0 (điện thoại, mã) đọc từng chữ số."""
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", s):
        return read_int(int(re.sub(r"[.,]", "", s)))
    m = re.fullmatch(r"(\d+)[.,](\d+)", s)
    if m:
        return read_number(m.group(1)) + " phẩy " + read_digits(m.group(2)) if m.group(2).startswith("0") \
            else read_number(m.group(1)) + " phẩy " + read_int(int(m.group(2)))
    if len(s) > 1 and s.startswith("0"):
        return read_digits(s)
    return read_int(int(s))


def read_time(h: int, m: int) -> str:
    return f"{read_int(h)} giờ" + (f" {read_int(m)}" if m else "")


_TN_RULES = [
    (re.compile(r"\b(\d{1,2}):(\d{2})(?::\d{2})?\b"), lambda m: read_time(int(m[1]), int(m[2]))),
    (re.compile(r"\b(\d{1,2})h(\d{2})?\b"), lambda m: read_time(int(m[1]), int(m[2] or 0))),
    (re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b"),
     lambda m: f"{read_int(int(m[1]))} tháng {read_int(int(m[2]))} năm {read_int(int(m[3]))}"),
    (re.compile(r"\b(\d{1,2})/(\d{1,2})\b"), lambda m: f"{read_int(int(m[1]))} tháng {read_int(int(m[2]))}"),
    (re.compile(r"(\d[\d.,]*)\s?%"), lambda m: read_number(m[1]) + " phần trăm"),
    (re.compile(r"(\d[\d.,]*)\s?k\b"), lambda m: read_number(m[1]) + " ka"),
    (re.compile(r"(\d[\d.,]*)\s?(tr|triệu)\b"), lambda m: read_number(m[1]) + " triệu"),
    (re.compile(r"(\d[\d.,]*)\s?(đ|vnđ|vnd|đồng)\b"), lambda m: read_number(m[1]) + " đồng"),
    (re.compile(r"(\d[\d.,]*)\s?°\s?c?\b"), lambda m: read_number(m[1]) + " độ"),
    (re.compile(r"\d+(?:[.,]\d+)*"), lambda m: " " + read_number(m[0].rstrip(".,")) + " "),
]


def tn(text: str) -> str:
    """Số -> chữ trên chuỗi đã lowercase. Mã chữ-số ('ron95', 'vtv3') được tách chữ và số."""
    for pat, fn in _TN_RULES[:-1]:
        text = pat.sub(fn, text)
    text = re.sub(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])", " ", text)
    pat, fn = _TN_RULES[-1]
    return pat.sub(fn, text)


# ---------------------------------------------------------------- dấu thanh

def _tone_pos(base: str) -> int | None:
    start = 0
    if base.startswith("qu"):
        start = 2
    elif base.startswith("gi") and len(base) > 2 and base[2] in VOWELS:
        start = 2
    run = []
    for i in range(start, len(base)):
        if base[i] in VOWELS:
            run.append(i)
        elif run:
            break
    if not run:
        return None
    mods = [i for i in run if base[i] in MOD_VOWELS]
    if mods:
        return mods[-1]
    if len(run) == 1:
        return run[0]
    if run[-1] < len(base) - 1:  # có âm cuối
        return run[-1]
    cluster = base[run[0]:run[-1] + 1]
    if cluster in ("oa", "oe", "uy"):  # kiểu mới: dấu ở nguyên âm sau (hoà, khoẻ, thuý)
        return run[-1]
    if len(run) == 3:
        return run[1]
    return run[0]


def fix_tone(word: str) -> str:
    """Đưa dấu thanh về một vị trí cố định ('hòa' và 'hoà' -> 'hoà', 'thúy' và 'thuý' -> 'thuý')."""
    d = unicodedata.normalize("NFD", word)
    tones = [c for c in d if c in TONE_MARKS]
    if len(tones) != 1:
        return word
    base = unicodedata.normalize("NFC", "".join(c for c in d if c not in TONE_MARKS))
    pos = _tone_pos(base)
    if pos is None:
        return word
    return unicodedata.normalize("NFC", base[:pos + 1] + tones[0] + base[pos + 1:])


def strip_tones(text: str) -> str:
    d = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(c for c in d if c not in TONE_MARKS))


# ---------------------------------------------------------------- pipeline

def normalize(text: str | None, mode: str = "full") -> str:
    t = " ".join(unicodedata.normalize("NFC", text or "").lower().split())
    if mode == "raw":
        return t
    t = tn(t)
    t = re.sub(r"[^\w\s]|_", " ", t)
    t = " ".join(fix_tone(w) for w in t.split())
    for pat, k in _EQUIV_RE:
        t = pat.sub(k, t)
    t = " ".join(t.split())
    if mode == "clean":
        t = " ".join(w for w in t.split() if w not in FILLERS)
    elif mode == "nodiac":
        t = strip_tones(t)
    return t


_VN_SYL = re.compile(r"^(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdđghklmnpqrstvx])?[aeiouy]{1,3}(ch|ng|nh|[cmnpt])?$")


def is_foreign(token: str) -> bool:
    """Token tiếng Anh xen: nằm trong bảng đồng nhất, hoặc toàn chữ ASCII mà không thành âm tiết tiếng Việt."""
    if token in EQUIV and token not in ("nghìn", "tỷ"):
        return True
    return bool(re.fullmatch(r"[a-z]+", token)) and not _VN_SYL.match(token)
