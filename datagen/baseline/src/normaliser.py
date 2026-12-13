"""Normaliser baseline: ép kiểu theo schema (spec 5.4), chưa ITN. Pha 2 kế thừa để đổi giá trị ngữ nghĩa.

Thêm hai bước hậu xử lý theo quy ước của gold:
- `drop_optional_below`: bỏ tham số không bắt buộc mà gold train dùng với tỉ lệ thấp hơn ngưỡng (tỉ lệ ở `arg_rates`,
  sinh bằng scripts/arg_rates.py). Scorer đòi tập khoá args khớp đúng, nên thừa `repeat`, `note`, `type`... là trượt call
  dù state không đổi. Tool không có trong thống kê thì giữ nguyên.
- `tool_name` của sys.ask_missing_info dạng tên tool MCP/API (`mcp__zaic__email__create_draft`, `email__create_draft`)
  được đổi về `email.create_draft`.
- `env_names`: `contacts.search.query` đổi về đúng tên trong danh bạ của mẫu (gold train khớp đúng tên 150/150 call:
  "cô Mai" -> "Cô giáo Mai", "mẹ" -> "Mẹ"); `flights.search` origin/destination tên thành phố -> mã IATA như gold.
"""
from __future__ import annotations

import json
import re
from dataclasses import replace

from src.coerce import coerce_args
from src.config import REPO_ROOT
from src.data import env_state

ASK = "sys.ask_missing_info"
MCP_PREFIX = "mcp__zaic__"
HONORIFICS = {"anh", "chị", "em", "cô", "chú", "bác", "ông", "bà", "cậu", "dì", "thím", "mợ", "con", "thằng", "bé",
              "của", "tôi", "mình", "tao"}
IATA = {"hà nội": "HAN", "nội bài": "HAN", "hồ chí minh": "SGN", "tp hcm": "SGN", "tphcm": "SGN", "sài gòn": "SGN",
        "tân sơn nhất": "SGN", "đà nẵng": "DAD", "huế": "HUI", "cần thơ": "VCA", "nha trang": "CXR", "cam ranh": "CXR",
        "phú quốc": "PQC", "đà lạt": "DLI", "quy nhơn": "UIH", "hải phòng": "HPH", "vinh": "VII", "côn đảo": "VCS",
        "buôn ma thuột": "BMV", "pleiku": "PXU", "thanh hóa": "THD", "thanh hoá": "THD", "đồng hới": "VDH",
        "chu lai": "VCL", "tuy hòa": "TBB", "rạch giá": "VKG", "cà mau": "CAH", "điện biên": "DIN", "vân đồn": "VDO"}


def _words(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def match_contact(query: str, names: list[str]) -> str:
    """Tên danh bạ duy nhất khớp query (bỏ đại từ xưng hô); không khớp hoặc nhiều tên khớp thì giữ query."""
    if query in names:
        return query
    same = [n for n in names if n.lower() == query.lower()]
    if len(same) == 1:
        return same[0]
    core = set(_words(query)) - HONORIFICS
    hits = [n for n in names if core and core <= set(_words(n))]
    return hits[0] if len(hits) == 1 else query


def iata(value: str) -> str:
    if re.fullmatch(r"[A-Z]{3}", value):
        return value
    key = re.sub(r"^(tp\.?|thành phố|sân bay)\s+", "", value.lower().strip())
    return IATA.get(key, value)


def plain_tool_name(name):
    if not isinstance(name, str):
        return name
    if name.startswith(MCP_PREFIX):
        name = name[len(MCP_PREFIX):]
    return name.replace("__", ".", 1) if "." not in name else name


DIGIT = {"không": 0, "một": 1, "mốt": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "lăm": 5,
         "sáu": 6, "bảy": 7, "tám": 8, "chín": 9}
_W = "|".join([*DIGIT, "mười", "mươi", "trăm", "linh", "lẻ"])
NUM_RUN = re.compile(rf"\b((?:(?:{_W})\s+)*(?:{_W}))\s*,?\s*(?=a còng\b)")  # cụm số ngay trước "a còng"


def spoken_number(words: list[str]) -> str:
    """"mười bốn" -> 14, "một trăm linh năm" -> 105; không có mười/mươi/trăm thì ghép từng chữ số:
    "hai không hai sáu" -> 2026, "năm mốt" -> 51."""
    if not {"mười", "mươi", "trăm"} & set(words):
        return "".join(str(DIGIT[w]) for w in words if w in DIGIT)
    n = cur = 0
    for w in words:
        if w == "trăm":
            n, cur = n + (cur or 1) * 100, 0
        elif w == "mười":
            cur += 10
        elif w == "mươi":
            cur *= 10
        elif w in DIGIT:
            cur += DIGIT[w]
    return str(n + cur)


def spoken_email(s: str) -> str:
    """Email đọc bằng lời: "mai chấm anh mười bốn a còng example chấm test" -> "mai.anh14@example.test".
    Chỉ đổi cụm số đứng ngay trước "a còng", tránh "năm", "ba" nghĩa thường ở chỗ khác trong câu."""
    if "a còng" not in s:
        return s
    s = NUM_RUN.sub(lambda m: spoken_number(m.group(1).split()) + " ", s)
    return re.sub(r"\s*\bchấm\b\s*", ".", re.sub(r"\s*\ba còng\b\s*", "@", s)).replace(" ", "")


CODE = re.compile(r"(?=\S*[^\W\d_])[\w-]*?(\d+)")  # mã có chữ, tận cùng là số: RV183, VTV6, RON95
NUM_WORDS = {*DIGIT, "mười", "mươi", "trăm", "linh", "lẻ"}
UNIT = {"giờ", "phút", "giây", "tiếng", "ngày", "tháng", "tuần", "người", "cái", "chiếc", "lần", "nghìn", "ngàn",
        "triệu", "tỷ", "tỉ", "đồng", "k", "lít", "ký", "cân", "độ", "phần", "trăm"}


def dedup_code_reading(text: str) -> str:
    """Bỏ phần đọc lặp mà splice ASR để lại sau mã: "RV183 một tám ba" -> "RV183", "VTV6 sáu" -> "VTV6",
    "RON95 chín lăm" -> "RON95", "A18 mười tám" -> "A18", "Check-in in" -> "Check-in".
    Chỉ bỏ khi cụm số đọc ra đúng phần số của mã và không đứng trước đơn vị ("VTV6 sáu giờ" giữ nguyên)."""
    w = text.split()
    out, i = [], 0
    while i < len(w):
        tok = w[i]
        out.append(tok)
        i += 1
        if m := CODE.fullmatch(tok):
            n = 0
            while i + n < len(w) and w[i + n].lower() in NUM_WORDS:
                n += 1
            for k in range(n, 0, -1):
                if spoken_number([x.lower() for x in w[i:i + k]]) == m[1] and \
                        (i + k == len(w) or w[i + k].lower() not in UNIT):
                    i += k
                    break
        elif "-" in tok and i < len(w) and w[i].lower() == tok.rsplit("-", 1)[1].lower():
            i += 1
    return " ".join(out)


class Normaliser:
    def __init__(self, drop_optional_below: float | None = None, arg_rates: str = "configs/arg_rates.json",
                 env_names: bool = False, **_):
        self.drop_below = drop_optional_below
        self.env_names = env_names
        self.rates = {}
        self._contacts: dict[str, list[str]] = {}
        if drop_optional_below is not None:
            with open(REPO_ROOT / arg_rates, encoding="utf-8") as f:
                self.rates = json.load(f)

    def contacts(self, sample_id: str) -> list[str]:
        """Tên trong danh bạ của mẫu, đọc từ state.json ban đầu (cùng data root với src.config)."""
        if sample_id not in self._contacts:
            names = []

            def walk(o):
                if isinstance(o, dict):
                    if isinstance(o.get("contacts"), list):
                        names.extend(c["name"] for c in o["contacts"] if isinstance(c, dict) and c.get("name"))
                    for v in o.values():
                        walk(v)
                elif isinstance(o, list):
                    for v in o:
                        walk(v)
            walk(env_state(sample_id))
            self._contacts[sample_id] = list(dict.fromkeys(names))
        return self._contacts[sample_id]

    def env_canon(self, name: str, args: dict, sample: dict) -> dict:
        if name == "contacts.search" and isinstance(args.get("query"), str):
            return {**args, "query": match_contact(args["query"], self.contacts(sample["id"]))}
        if name == "flights.search":
            return {k: iata(v) if k in ("origin", "destination") and isinstance(v, str) else v
                    for k, v in args.items()}
        return args

    def drop_rare(self, name: str, args: dict, spec: dict) -> dict:
        stats = self.rates.get(name)
        if not stats or not stats.get("n"):
            return args
        params = spec.get("parameters") or {}
        # x-one-of: mỗi nhóm thay cho tham số bắt buộc (vd. sms.send cần contact_id hoặc phone_number) -> không bỏ
        required = set(params.get("required") or []) | {k for g in params.get("x-one-of") or [] for k in g}
        return {k: v for k, v in args.items()
                if k in required or stats["args"].get(k, 0.0) >= self.drop_below}

    def canonicalise(self, call, sample: dict, spec: dict, cache: dict):
        args = coerce_args(call.arguments, spec)
        args = {k: spoken_email(v) if isinstance(v, str) else
                [spoken_email(x) if isinstance(x, str) else x for x in v] if isinstance(v, list) else v
                for k, v in args.items()}
        if call.name == ASK:
            if "tool_name" in args:
                args = {**args, "tool_name": plain_tool_name(args["tool_name"])}
        elif self.drop_below is not None:
            args = self.drop_rare(call.name, args, spec)
        if self.env_names and call.name != ASK:
            args = self.env_canon(call.name, args, sample)
        return replace(call, arguments=args)
