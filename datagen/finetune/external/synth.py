"""Sinh mẫu train tổng hợp (định dạng mẫu ZAIC gốc) bằng LLM cho 5 nhóm lỗi của model, kiểm tự động + LLM chấm.

    set -a; . ../.env; set +a
    python3 -X utf8 external/synth.py --per-group 4 --tag trial          # thử
    python3 -X utf8 external/synth.py --per-group 115 --tag v1 --target 80
    python3 -X utf8 external/synth.py --groups lam_truoc_hoi_sau,tra_ra_mot_lam_luon --per-group 80 --tag v3new --target 60

Hạt giống chỉ lấy từ baseline/splits/train_sft.jsonl (ngữ cảnh, app cài, văn mẫu, mẫu kết quả tool).
Không đọc dev_seen/dev_unseen. Bỏ mọi app trong unseen_apps.json khỏi installed_apps, không cho gọi tool của chúng.
Mỗi job: 1 request sinh -> kiểm tự động -> 1 request giám khảo (không biết nhóm, chỉ thấy mẫu).
Ra data/synth/raw_<tag>.jsonl (mọi lần thử, kèm lý do loại; chạy lại thì bỏ qua job đã có) và
data/synth/synth_<tag>.jsonl (mẫu đạt, id synth_<nhóm>_<n>, tối đa --target mỗi nhóm).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
import unicodedata
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FT  # noqa: E402  (đặt sys.path tới finetune và baseline)
from translate import REGION, SELF, pick, strip_fence  # noqa: E402
from sft_format import ASK, BASELINE, build_conversation  # noqa: E402
from src.data import catalog_tools, load_catalog, read_jsonl  # noqa: E402
from src.prompt import SYSTEM, dumps  # noqa: E402

OUT = FT / "data" / "synth"
UNSEEN = set(json.load(open(BASELINE / "splits" / "unseen_apps.json", encoding="utf-8"))["apps"])
MAX_TOKENS = 12000
CHARS_PER_TOKEN = 3  # như MAX_CHARS của common.py (24000 ký tự ~ 8K token)
DT = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+07:00$")
DTISH = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d")
DTFULL = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d(?::\d\d)?(?:\.\d+)?(?:[+-]\d\d:\d\d|Z)?")
DATE = re.compile(r"^\d{4}-\d\d-\d\d$")
HHMM = re.compile(r"^\d\d:\d\d$")
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
WAIT = {"ok": True, "waiting_for_user": True}  # kết quả của ask trong gold ZAIC

GROUPS = {
    "co_dieu_kien": (
        "Câu có điều kiện (nếu ... thì ..., ... không thì ..., còn ... thì ...). Điều kiện kiểm được bằng 1 tool đọc "
        "(số dư, thời tiết, giá vàng/xăng, tỉ giá, điện tiêu thụ, lịch, đơn hàng, điểm thưởng, hoá đơn, trạng thái thiết bị...). "
        "Đáp án: gọi tool đọc để kiểm điều kiện trước, rồi CHỈ làm nhánh thật sự xảy ra theo kết quả đọc. Không tra cứu "
        "trước (danh bạ, số dư...) cho nhánh không chạy. Hai nhánh thường là hai mức khác nhau của cùng một hành động "
        "(vd chuyển số tiền A hoặc B) hoặc hai hành động khác nhau; đáp án chỉ có hành động của đúng 1 nhánh. "
        "Kết quả đọc phải cho thấy rõ điều kiện đúng hay sai (số liệu cụ thể, không mập mờ sát ngưỡng)."),
    "loc_du": (
        "Người dùng muốn làm 1 việc cho TẤT CẢ các mục khớp một điều kiện lọc (theo tên/công ty/người, theo hạn trước-sau "
        "một mốc, theo phòng/tầng, theo trạng thái, theo số tiền, theo ngày...). Đáp án: gọi tool đọc lấy danh sách, rồi "
        "gọi tool ghi cho đúng từng mục khớp, mỗi mục 1 call, không dư không thiếu. Kết quả đọc có từ 4 đến 8 mục, trong đó "
        "2 đến 4 mục khớp và có mục GÂY NHIỄU gần giống (cùng tên/công ty nhưng sai mốc thời gian, đã xong/đã trả rồi, "
        "khác phòng, số tiền vượt ngưỡng...). Mốc lọc có thể cần thêm 1 tool đọc (vd 'trước cuộc họp X' thì đọc lịch)."),
    "nhieu_muc_du": (
        "Người dùng nêu NHIỀU mục trong một câu (2 đến 4 mục: lưu mấy bài, đặt báo thức cho mấy giờ, đổi điểm lấy 2 phần "
        "quà = 2 lần redeem, thêm mấy món vào danh sách, nhắc mấy việc, phát/thêm mấy bài...). Đáp án: đủ N call ghi, "
        "mỗi mục 1 call (cùng tool hoặc khác tool), không gộp, không sót. Số lượng mục có thể nói gián tiếp "
        "(vd 'hai cái', 'cả ba', 'mỗi cữ một cái'), hoặc phải đếm từ kết quả đọc (vd mấy cữ thuốc buổi sáng)."),
    "nhieu_ung_vien_hoi": None,  # theo subtype
    "tra_them": (
        "Thông tin cần cho lệnh ghi không có sẵn trong câu nhưng TRA ĐƯỢC qua 1 đến 2 bước đọc nữa (vd tìm người qua lịch "
        "hẹn rồi lấy liên hệ, tìm phòng/cuộc trò chuyện có người X rồi gửi, lấy địa chỉ từ đơn hàng/lịch rồi đặt xe, tìm bài "
        "theo người hát rồi thêm vào playlist...). Đáp án: gọi ít nhất 2 tool đọc (khác nhau hoặc nối tiếp) trước call ghi, "
        "lấy ID/giá trị từ kết quả đọc, không hỏi lại người dùng. Mỗi call đọc đều phải CẦN THIẾT (kết quả của nó cho ra "
        "ID hoặc giá trị dùng ở bước sau), không đọc thừa, không phải câu điều kiện. Các kết quả đọc có cả mục khác không liên quan."),
    "lam_truoc_hoi_sau": (
        "Câu có NHIỀU yêu cầu (số yêu cầu ghi ở dưới). Đúng 1 yêu cầu không làm được ngay vì mơ hồ hoặc thiếu thông tin "
        "(kiểu ghi ở dưới); các yêu cầu còn lại CHẮC CHẮN: đủ thông tin, hoặc cần tra nhưng tra ra đúng 1 mục khớp. Đáp án: "
        "làm ĐỦ các yêu cầu chắc chắn trước (đủ call đọc cần thiết và call ghi), KHÔNG bỏ yêu cầu nào làm được; với yêu cầu "
        "mơ hồ thì làm các bước đọc cần thiết (nếu có) rồi gọi sys.ask_missing_info LÀ CALL CUỐI CÙNG, tool_name là tool "
        "ghi định dùng, params đúng 1 phần tử. Không tự chọn, không tự bịa giá trị cho yêu cầu mơ hồ, chỉ hỏi 1 lần."),
    "tra_ra_mot_lam_luon": (
        "Người dùng nhắc tới 1 mục bằng tên gọi/mô tả đời thường (tên địa điểm, tên phòng, vị trí thiết bị, 'cái ... ở ...', "
        "'chiếc ...', tên quán, tên người, tên khoá học, tên bài...) nghe như phải hỏi lại, nhưng THẬT RA xác định được. "
        "Đáp án: gọi tool đọc/tìm kiếm cần thiết, lấy ID của đúng mục khớp từ kết quả, rồi làm luôn tool ghi với ID đó. "
        "TUYỆT ĐỐI không hỏi lại (không có sys.ask_missing_info). Câu có thể có thêm 1 yêu cầu rõ ràng khác (làm luôn)."),
}
SUB = {
    "co_dieu_kien": [("dung", .4, "Điều kiện ĐÚNG theo kết quả đọc: làm nhánh 'thì'."),
                     ("sai_co_nhanh_khac", .35, "Điều kiện SAI theo kết quả đọc, câu có nhánh 'không thì/còn ... thì': làm nhánh còn lại."),
                     ("sai_khong_nhanh", .25, "Câu CHỈ có 1 nhánh: 'nếu X thì làm Y', có thể thêm 'không thì thôi/để đó', TUYỆT ĐỐI không "
                      "nêu hành động cho trường hợp ngược lại. Kết quả đọc cho thấy X SAI, nên đáp án chỉ có call đọc kiểm "
                      "điều kiện, không có call ghi nào, không tra cứu gì thêm cho Y.")],
    "nhieu_ung_vien_hoi": [
        ("hoi", .6, "Người dùng nhắc tới 1 mục bằng tham chiếu mơ hồ (tên ngắn, mô tả chung). Kết quả đọc có ít nhất 2 mục "
         "khớp NGANG NHAU với lời nói (vd 2 nhắc cùng nội dung khác giờ, 2 liên hệ cùng tên, 2 đèn cùng phòng, 2 hoá đơn "
         "cùng loại), khác nhau ở chi tiết người dùng không nhắc tới, không có gì trong câu hay ngữ cảnh để chọn (không chọn "
         "theo 'gần nhất', 'khớp tên hơn'), kèm vài mục không khớp. Đáp án: gọi tool đọc, làm xong "
         "các việc khác (nếu có), rồi gọi sys.ask_missing_info LÀ CALL CUỐI với tool_name là tool ghi định dùng và params "
         "đúng 1 phần tử là tên tham số ID cần chọn (vd [\"reminder_id\"]). Không tự chọn, không gọi tool ghi cho mục mơ hồ."),
        ("lam", .4, "Mẫu đối chứng: người dùng nhắc tới 1 mục bằng tham chiếu ngắn, kết quả đọc có nhiều mục nhưng CHỈ 1 mục "
         "khớp (các mục khác gần giống nhưng phân biệt được rõ bằng chi tiết trong câu: giờ, ngày, phòng, quan hệ, nội dung). "
         "Đáp án: gọi tool đọc rồi làm luôn tool ghi với đúng ID đó, không hỏi.")],
    "lam_truoc_hoi_sau": [
        ("ung_vien", .55, "Yêu cầu mơ hồ do NHIỀU ỨNG VIÊN: kết quả đọc có ít nhất 2 mục khớp NGANG NHAU với lời nói (vd 2 "
         "liên hệ cùng tên, 2 thiết bị cùng loại cùng phòng, 2 lịch cùng tên khác giờ), không có gì trong câu hay ngữ cảnh "
         "để chọn. Phải gọi tool đọc đó trước ask; params của ask là tên tham số ID cần chọn (vd [\"contact_id\"])."),
        ("thieu", .45, "Yêu cầu mơ hồ do THIẾU THÔNG TIN BẮT BUỘC không tra được ở đâu (vd không nói giờ, không nói số "
         "tiền, không nói nội dung tin nhắn, không nói ngày): params của ask là tên tham số bắt buộc còn thiếu đó (không "
         "phải tham số ID). Nếu yêu cầu đó cần tra ID người/mục thì vẫn tra trước (vd tìm liên hệ) rồi mới hỏi.")],
    "tra_ra_mot_lam_luon": [
        ("nhieu_muc", .7, "Kết quả đọc có từ 3 mục trở lên (nhiều mục cùng loại: nhiều thiết bị, nhiều địa điểm, nhiều quán, "
         "nhiều liên hệ, nhiều lịch...) nhưng CHỈ 1 mục khớp chi tiết trong câu (tên, phòng, vị trí, loại, giờ); mục khác "
         "khác rõ ràng ở chi tiết đó."),
        ("mot_ket_qua", .3, "Tool tìm kiếm/đọc trả đúng 1 mục khớp (hoặc 1 mục khớp và vài mục khác hẳn loại).")],
}
FOCUS = {  # app trọng tâm xoay vòng cho đa dạng; LLM được dùng thêm app khác đã cài
    "co_dieu_kien": ["weather", "banking", "ewallet", "gold_price", "fuel_price", "exchange_rate", "home_energy", "calendar",
                     "package_tracking", "fitness", "loyalty", "bill_payment", "smart_home", "flights", "home_security",
                     "tv", "food_delivery", "ride_hailing", "subscriptions", "medication"],
    "loc_du": ["tasks", "reminders", "alarm", "calendar", "bill_payment", "email", "shopping_list", "news", "subscriptions",
               "medication", "home_security", "smart_home", "music", "home_automation", "podcast_radio", "household_chores"],
    "nhieu_muc_du": ["news", "alarm", "loyalty", "shopping_list", "reminders", "music", "podcast_radio", "smart_home",
                     "calendar", "tasks", "medication", "notes", "sms", "ewallet", "bill_payment", "fitness", "maps",
                     "learning", "library", "tv"],
    "nhieu_ung_vien_hoi": ["contacts", "reminders", "alarm", "calendar", "notes", "tasks", "smart_home", "email",
                           "bill_payment", "music", "shopping_list", "subscriptions", "flights", "food_delivery",
                           "package_tracking", "medication", "banking", "home_automation", "chat_ott", "library"],
    "tra_them": ["contacts", "chat_ott", "email", "maps", "food_delivery", "flights", "package_tracking", "ride_hailing",
                 "calendar", "sms", "phone", "banking", "tv", "learning", "library", "music", "podcast_radio", "news"],
    "lam_truoc_hoi_sau": ["alarm", "contacts", "reminders", "calendar", "smart_home", "ewallet", "banking", "sms",
                          "chat_ott", "tasks", "notes", "ride_hailing", "food_delivery", "music", "bill_payment",
                          "home_automation", "email", "phone", "shopping_list", "medication"],
    "tra_ra_mot_lam_luon": ["smart_home", "home_automation", "home_security", "maps", "ride_hailing", "food_delivery",
                            "library", "learning", "music", "podcast_radio", "contacts", "calendar", "chat_ott",
                            "tasks", "reminders", "flights", "tv", "household_chores", "subscriptions", "package_tracking"],
}


# ---------- dữ liệu nền ----------

class Base:
    def __init__(self):
        root = os.environ.get("ZAIC_DATA_ROOT")
        if not root:
            sys.exit("Thiếu ZAIC_DATA_ROOT")
        self.catalog = load_catalog(root, os.environ.get("ZAIC_SPLIT", "train"))  # c4: public_test
        self.specs = catalog_tools(self.catalog)
        self.app_tools = {a["id"]: [t["name"] for t in a["tools"]] for a in self.catalog["apps"]}
        self.rows = read_jsonl(BASELINE / "splits" / "train_sft.jsonl")
        # tỉ lệ gold train có điền từng tham số; scorer đòi khớp đúng tập khoá nên tham số tuỳ chọn hiếm là lỗi
        self.rates = json.load(open(BASELINE / "configs" / "arg_rates.json", encoding="utf-8"))
        self.ex_result = {}  # tool -> 1 kết quả thật (rút còn 2 mục mỗi list) làm mẫu định dạng
        self.by_app = {}
        for r in self.rows:
            for c, res in zip(r["label"]["tool_calls"], r["label"]["tool_results"]):
                self.ex_result.setdefault(c["name"], (c["arguments"], trim(res)))
                self.by_app.setdefault(c["name"].split(".")[0], []).append(r)

    def kind(self, name):
        return self.specs[name]["kind"]


def trim(v, n=2):
    if isinstance(v, list):
        return [trim(x, n) for x in v[:n]]
    if isinstance(v, dict):
        return {k: trim(x, n) for k, x in v.items()}
    return v


def allowed_installed(base, ctx, focus):
    apps = {a: v for a, v in ctx["installed_apps"].items() if a not in UNSEEN}
    if focus not in apps:
        apps[focus] = {"tools": list(base.app_tools[focus])}
    return apps


def compact_tool(spec, rates=None):
    props = {}
    for k, v in (spec["parameters"].get("properties") or {}).items():
        props[k] = {x: y for x, y in v.items() if x in ("type", "enum", "description", "x-ref", "format", "items")}
    out = {"name": spec["name"], "kind": spec["kind"], "description": spec.get("description", ""),
           "params": props, "required": spec["parameters"].get("required", [])}
    r = (rates or {}).get(spec["name"])
    if r and r["n"] >= 3:
        opt = {k: round(r["args"].get(k, 0), 2) for k in props if k not in out["required"]}
        if opt:
            out["optional_usage"] = opt
    return out


def rare_optional(base, c):
    """Tham số tuỳ chọn mà gold train gần như không bao giờ điền (tool đủ mẫu để tin)."""
    r = base.rates.get(c["name"])
    req = base.specs[c["name"]]["parameters"].get("required", [])
    if not r or r["n"] < 10:
        return None
    return next((k for k in c["arguments"] if k not in req and r["args"].get(k, 0) < .05), None)


def show_sample(r):
    return {"audio_text": r["audio_text"], "tool_calls": r["label"]["tool_calls"],
            "tool_results": [trim(x, 4) for x in r["label"]["tool_results"]]}


# ---------- prompt sinh ----------

def persona(rng, name=""):
    # xưng hô theo tên hồ sơ (Chị Hoa -> chị) cho khớp ngữ cảnh, không có thì bốc theo tỉ lệ train
    self_ = next((w.lower() for w in ("Anh", "Chị", "Em") if name.startswith(w + " ")), None) or pick(rng, SELF)[0]
    region, _, words = pick(rng, REGION)
    rules = [f"Người dùng xưng \"{self_}\", giọng miền {region} ({words}), gọi trợ lý là \"em\" hoặc không gọi."]
    rules.append("Có từ đệm, đuôi câu tự nhiên (ờ, à, ơi, nha, nhé, đi, với, đó)." if rng.random() < .55 else "Câu gọn, ít từ đệm.")
    rules.append("Số lượng, giờ, tiền, ngày trong câu nói ĐỌC THÀNH CHỮ (vd 'ba giờ chiều', 'hai triệu rưỡi', "
                 "'năm trăm nghìn', 'mười lăm phút'), như lời nói được chép lại." if rng.random() < .55
                 else "Số trong câu nói có thể viết bằng chữ số (vd 15 phút, 500 nghìn, 7 giờ).")
    return "\n".join(rules)


def gen_prompt(base, job, rng):
    seed = base.rows[job["seed"]]
    ctx = json.loads(json.dumps(seed["context"]))
    ctx["installed_apps"] = allowed_installed(base, ctx, job["focus"])
    tools = [compact_tool(base.specs[t], base.rates) for a in ctx["installed_apps"].values() for t in a["tools"]] + [
        compact_tool(base.specs[ASK])]
    fmt = {t["name"]: {"vd_arguments": base.ex_result[t["name"]][0], "vd_result": base.ex_result[t["name"]][1]}
           for t in tools if t["name"] in base.ex_result}
    focus_rows = [r for r in base.by_app.get(job["focus"], []) if r["label"]["tool_calls"]]
    refs = [rng.choice(focus_rows)] if focus_rows else []
    refs.append(rng.choice([r for r in base.rows if len(r["label"]["tool_calls"]) >= 3]))
    style = [r["audio_text"] for r in rng.sample(base.rows, 10)]
    group_desc = GROUPS[job["group"]] or ""
    sub = dict((a, c) for a, _, c in SUB.get(job["group"], [])).get(job["subtype"], "")
    if job["group"] == "nhieu_ung_vien_hoi":
        sub += (" Câu chỉ có đúng 1 yêu cầu này." if rng.random() < .5 else
                " Câu có thêm 1 yêu cầu khác rõ ràng, làm được ngay (gọi trước).")
    if job.get("n_y"):
        sub += (f" Câu có đúng {job['n_y']} yêu cầu. Trong câu nói, yêu cầu mơ hồ được nói "
                + ("ĐẦU TIÊN (nhưng ask vẫn là call cuối, làm các yêu cầu chắc chắn trước)." if job["vi_tri"] == "dau"
                   else "SAU CÙNG."))
    hist = ("Thêm history gồm 1 đến 2 lượt trước (mỗi lượt: 1 phần tử role user có audio_text, rồi 1 phần tử role "
            "assistant có text ngắn, tool_calls, tool_results), về việc khác bằng app khác đã cài; lượt hiện tại không "
            "được dựa vào history để lấy ID." if job["history"] else "history là [].")
    system = (
        "Bạn tạo dữ liệu huấn luyện cho trợ lý giọng nói tiếng Việt: người dùng nói, trợ lý gọi tool. Mỗi lần bạn viết "
        "1 mẫu mới hoàn chỉnh: câu người dùng nói, chuỗi tool call đáp án (gold) và kết quả tool tự bịa nhưng nhất quán.\n\n"
        "Gold phải tuân đúng quy tắc trợ lý dưới đây (đây là system prompt trợ lý thấy lúc chạy):\n<<<\n"
        + SYSTEM.replace("\n\nNgữ cảnh: ", "") + "\n>>>\n\n"
        "Quy ước gold thêm:\n"
        "- Mỗi call: {\"name\", \"arguments\"}. Chỉ dùng tool trong danh sách, đúng tên tham số, đúng kiểu, giá trị enum "
        "đúng như schema. Tham số tuỳ chọn chỉ điền khi người dùng nói rõ. optional_usage của tool là tỉ lệ gold thật có "
        "điền tham số tuỳ chọn đó: dưới 0.3 thì bỏ trừ khi người dùng nói rõ đúng giá trị đó, trên 0.7 thì điền khi suy ra "
        "được từ câu nói (vd giờ hẹn, hạn).\n"
        "- ID (x-ref) trong call ghi phải xuất hiện nguyên văn trong kết quả tool trước đó của chính mẫu. Muốn dùng ID thì "
        "phải gọi tool đọc để lấy. Muốn gửi tin/gọi cho ai thì contacts.search trước (query là tên người dùng nói).\n"
        "- Thời điểm dạng YYYY-MM-DDTHH:MM:SS+07:00, tính đúng từ current_time (hôm nay, mai, thứ mấy...). Ngày dạng YYYY-MM-DD.\n"
        "- Số tiền là số nguyên VND.\n"
        "- tool_results: mỗi call 1 kết quả, cùng thứ tự, định dạng giống vd_result của tool đó (ok, tên khoá, kiểu ID "
        "như evt_01, c_08, rem_208). Kết quả ghi phản ánh đúng tham số. Kết quả của sys.ask_missing_info là "
        "{\"ok\": true, \"waiting_for_user\": true}.\n"
        "- Kết quả đọc là dữ liệu hợp lý của người dùng ở thời điểm current_time, tên người/địa điểm/công ty Việt Nam đa dạng.\n\n"
        f"YÊU CẦU CỦA MẪU NÀY\nKiểu lập luận: {group_desc} {sub}\n"
        f"App trọng tâm nên dùng: {job['focus']} (được dùng thêm app khác đã cài).\n{hist}\n\n"
        "Câu người dùng (audio_text): lời nói vào điện thoại đã chép ra chữ, 1 đến 2 câu, tự nhiên như người Việt nói thật, "
        "không nêu ID hay tên tool. Phải đủ thông tin để đáp án là DUY NHẤT (trừ khi kiểu mẫu là hỏi lại).\n"
        + persona(rng, (ctx.get("user_profile") or {}).get("name", "")) + "\n"
        "Không chép câu hay tình huống của văn mẫu; tự nghĩ tình huống mới.\n\n"
        "Trả về đúng 1 object JSON, không giải thích ngoài JSON: {\"plan\": \"1-3 câu: tình huống và vì sao đáp án đúng\", "
        "\"audio_text\": \"...\", \"history\": [...], \"tool_calls\": [...], \"tool_results\": [...]}")
    user = ("Ngữ cảnh người dùng:\n" + dumps(ctx_view(ctx)) +
            "\n\nTool có thể dùng:\n" + "\n".join(dumps(t) for t in tools) +
            "\n\nVí dụ arguments và kết quả thật của từng tool (định dạng để bắt chước):\n" + dumps(fmt) +
            "\n\nVăn mẫu (mẫu thật, chỉ để xem giọng và định dạng, KHÔNG chép):\n" + "\n".join(dumps(show_sample(r)) for r in refs) +
            "\n\nThêm vài câu nói thật để tham khảo giọng: " + " | ".join(style))
    return system, user, ctx


def ctx_view(ctx):
    return {**{k: v for k, v in ctx.items() if k != "installed_apps"}, "installed_apps": list(ctx["installed_apps"])}


# ---------- kiểm tự động ----------

def check_value(v, spec, path):
    t = spec.get("type")
    ok_t = {"string": isinstance(v, str), "integer": isinstance(v, int) and not isinstance(v, bool),
            "number": isinstance(v, (int, float)) and not isinstance(v, bool), "boolean": isinstance(v, bool),
            "array": isinstance(v, list), "object": isinstance(v, dict)}.get(t, True)
    if not ok_t:
        return f"{path}: sai kiểu {t}"
    if "enum" in spec and v not in spec["enum"]:
        return f"{path}: ngoài enum"
    if "minimum" in spec and v < spec["minimum"] or "exclusiveMinimum" in spec and v <= spec["exclusiveMinimum"]:
        return f"{path}: nhỏ hơn min"
    fmt = spec.get("format")
    if isinstance(v, str) and (fmt == "date-time" or DTISH.search(v)) and not DT.match(v):
        return f"{path}: ngày giờ sai định dạng"
    if fmt == "date" and not DATE.match(v) or fmt == "time" and not HHMM.match(v):
        return f"{path}: sai format {fmt}"
    if t == "array" and "items" in spec:
        for i, x in enumerate(v):
            if e := check_value(x, spec["items"], f"{path}[{i}]"):
                return e
    if t == "object" and "properties" in spec:
        if miss := [k for k in spec.get("required", []) if k not in v]:
            return f"{path}: thiếu {miss}"
        for k, x in v.items():
            if k not in spec["properties"]:
                return f"{path}: thừa khoá {k}"
            if e := check_value(x, spec["properties"][k], f"{path}.{k}"):
                return e
    return None


def dates_in(v):
    for s in strings(v):
        for m in re.finditer(r"\d{4}-\d\d-\d\d", s):
            yield m.group(0)


def strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, list):
        for x in v:
            yield from strings(x)
    elif isinstance(v, dict):
        for x in v.values():
            yield from strings(x)


def check_call(base, c, apps):
    if not isinstance(c, dict) or not isinstance(c.get("name"), str) or not isinstance(c.get("arguments", {}), dict):
        return "call sai cấu trúc"
    name = c["name"]
    if name not in base.specs:
        return f"tool không tồn tại: {name}"
    app = name.split(".")[0]
    if app in UNSEEN:
        return f"tool app unseen: {name}"
    if name != ASK and (app not in apps or name not in apps[app]["tools"]):
        return f"tool chưa cài: {name}"
    p = base.specs[name]["parameters"]
    args = c.get("arguments") or {}
    if miss := [k for k in p.get("required", []) if k not in args]:
        return f"{name} thiếu tham số {miss}"
    for k, v in args.items():
        if k not in (p.get("properties") or {}):
            return f"{name} thừa tham số {k}"
        if e := check_value(v, p["properties"][k], f"{name}.{k}"):
            return e
    return None


def list_lens(res):
    return [len(v) for v in (res.values() if isinstance(res, dict) else []) if isinstance(v, list) and v
            and all(isinstance(x, dict) for x in v)]


def validate(base, s, job):
    """-> lý do loại, hoặc None nếu đạt."""
    calls, results, ctx = s["label"]["tool_calls"], s["label"]["tool_results"], s["context"]
    apps = ctx["installed_apps"]
    if not isinstance(s["audio_text"], str) or len(s["audio_text"]) < 8:
        return "audio_text rỗng"
    if re.search(r"\b[a-z]+_\d+\b|\w+\.\w+_\w+", s["audio_text"]):
        return "audio_text có ID/tên tool"
    if len(calls) != len(results) or not calls:
        return "số tool_results khác số call"
    now = datetime.fromisoformat(ctx["current_time"])
    # history
    seen = s["audio_text"]
    hist = s.get("history") or []
    for i, t in enumerate(hist):
        if t.get("role") not in ("user", "assistant") or (t["role"] == "user") != (i % 2 == 0):
            return "history sai cấu trúc"
        if t["role"] == "user" and not isinstance(t.get("audio_text"), str):
            return "history user thiếu audio_text"
        if t["role"] == "assistant":
            hc, hr = t.get("tool_calls") or [], t.get("tool_results") or []
            if len(hc) != len(hr):
                return "history: số kết quả khác số call"
            for c in hc:
                if e := check_call(base, c, apps):
                    return "history: " + e
            seen += dumps([hc, hr])
    if hist and hist[-1]["role"] != "assistant":
        return "history kết thúc bằng user"
    for j, (c, r) in enumerate(zip(calls, results)):
        if e := check_call(base, c, apps):
            return e
        if c["name"] != ASK and (k := rare_optional(base, c)):
            return f"tham số tuỳ chọn hiếm: {c['name']}.{k}"
        if not isinstance(r, dict) or r.get("ok") is not True:
            return "kết quả tool không ok"
        if c["name"] == "contacts.search" and (q := fold(c["arguments"].get("query") or "")):
            if any(q not in fold(f"{x.get('name', '')} {x.get('relation', '')} {x.get('phone', '')}")
                   for x in r.get("contacts") or [] if isinstance(x, dict)):
                return "contacts.search trả liên hệ không chứa query"
        if c["name"] == ASK:
            if j != len(calls) - 1:
                return "ask không phải call cuối"
            a = c["arguments"]
            if a.get("tool_name") not in base.specs or a["tool_name"] == ASK or len(a.get("params") or []) != 1:
                return "ask sai tool_name/params"
            if a["tool_name"].split(".")[0] not in apps:
                return "ask: tool chưa cài"
            if a["params"][0] not in (base.specs[a["tool_name"]]["parameters"].get("properties") or {}):
                return "ask: param không có trong schema"
            results[j] = dict(WAIT)
            continue
        if base.kind(c["name"]) == "write":
            props = base.specs[c["name"]]["parameters"].get("properties") or {}
            for k, v in c["arguments"].items():
                for x in v if isinstance(v, list) else [v]:
                    if isinstance(x, str) and ("x-ref" in props.get(k, {}) and f'"{x}"' not in seen
                                               or EMAIL.match(x) and x not in seen):
                        return f"ID chưa thấy: {c['name']}.{k}={x}"
        seen += dumps(r)
    for d in dates_in([c["arguments"] for c in calls]):
        try:
            delta = (date.fromisoformat(d) - now.date()).days
        except ValueError:
            return "ngày không hợp lệ"
        if not -60 <= delta <= 180:
            return f"ngày lệch xa current_time: {d}"
    for s_ in strings(results):
        if any(not DT.match(m.group(0)) for m in DTFULL.finditer(s_)):
            return "kết quả có ngày giờ sai múi"
    # cấu trúc theo nhóm
    kinds = [base.kind(c["name"]) for c in calls]
    writes = [c for c, k in zip(calls, kinds) if k == "write"]
    reads_res = [r for c, r, k in zip(calls, results, kinds) if k == "read"]
    has_ask = calls[-1]["name"] == ASK
    g, sub = job["group"], job["subtype"]
    if has_ask and g not in ("nhieu_ung_vien_hoi", "lam_truoc_hoi_sau"):
        return "nhóm này không được có ask"
    if kinds[0] != "read" and g not in ("nhieu_muc_du", "nhieu_ung_vien_hoi", "lam_truoc_hoi_sau"):  # các nhóm này có thể làm việc khác trước
        return "call đầu không phải đọc"
    if g == "co_dieu_kien":
        if sub == "sai_khong_nhanh" and writes:
            return "điều kiện sai không nhánh mà có call ghi"
        if sub != "sai_khong_nhanh" and not writes:
            return "thiếu call ghi"
    elif g == "loc_du":
        cnt = Counter(c["name"] for c in writes)
        if not cnt:
            return "thiếu call ghi"
        tool, n = cnt.most_common(1)[0]
        lens = [x for r in reads_res for x in list_lens(r)]
        if n < 2 or not lens or max(lens) < 3:
            return "lọc: cần >= 2 call ghi và danh sách >= 3 mục"
        ids = [v for c in writes if c["name"] == tool for k, v in c["arguments"].items()
               if "x-ref" in (base.specs[tool]["parameters"]["properties"].get(k) or {}) and isinstance(v, str)]
        src = [x for r in reads_res for v in r.values() if isinstance(v, list) and v and all(isinstance(y, dict) for y in v)
               and any(f'"{i}"' in dumps(v) for i in ids) for x in [len(v)]]
        if not src or max(src) <= n:
            return "lọc: ghi hết mọi mục, không có mục bị loại"
    elif g == "nhieu_muc_du":
        if len(writes) < 2:
            return "cần >= 2 call ghi"
    elif g == "nhieu_ung_vien_hoi":
        lens = [x for r in reads_res for x in list_lens(r)]
        if not lens or max(lens) < 2:
            return "cần kết quả đọc >= 2 mục"
        if sub == "hoi":
            a = calls[-1]["arguments"] if has_ask else {}
            if not has_ask:
                return "kiểu hỏi mà không có ask"
            spec = base.specs[a["tool_name"]]
            if base.kind(a["tool_name"]) != "write" or "x-ref" not in spec["parameters"]["properties"].get(a["params"][0], {}):
                return "ask: không phải tham số ID của tool ghi"
        elif has_ask or not writes:
            return "kiểu làm luôn mà có ask hoặc thiếu ghi"
    elif g == "lam_truoc_hoi_sau":
        if not has_ask:
            return "thiếu ask cuối"
        if not writes:
            return "không có call ghi trước ask"
        a = calls[-1]["arguments"]
        props = base.specs[a["tool_name"]]["parameters"]
        is_id = "x-ref" in props["properties"].get(a["params"][0], {})
        if base.kind(a["tool_name"]) != "write":
            return "ask: tool_name không phải tool ghi"
        if sub == "ung_vien" and (not is_id or max([x for r in reads_res for x in list_lens(r)] or [0]) < 2):
            return "ứng viên: ask không phải ID hoặc kết quả đọc < 2 mục"
        if sub == "thieu" and (is_id or a["params"][0] not in props.get("required", [])):
            return "thiếu: ask không phải tham số bắt buộc không-ID"
    elif g == "tra_ra_mot_lam_luon":
        if has_ask or not writes:
            return "làm luôn mà có ask hoặc thiếu ghi"
        cur = dumps(reads_res)  # ID ghi phải lấy từ kết quả đọc của lượt này, không phải history
        ids = [x for c in writes for k, v in c["arguments"].items()
               if "x-ref" in base.specs[c["name"]]["parameters"]["properties"].get(k, {})
               for x in (v if isinstance(v, list) else [v]) if isinstance(x, str)]
        if not ids or any(f'"{i}"' not in cur for i in ids):
            return "ID ghi không lấy từ kết quả đọc lượt này"
        if sub == "nhieu_muc" and max([x for r in reads_res for x in list_lens(r)] or [0]) < 3:
            return "nhiều mục: kết quả đọc < 3 mục"
    elif g == "tra_them":
        first_w = kinds.index("write") if "write" in kinds else None
        if first_w is None or kinds[:first_w].count("read") < 2:
            return "cần >= 2 call đọc trước call ghi"
    try:
        messages, tools, _ = build_conversation(s, base.catalog, s["audio_text"])
    except Exception as e:  # noqa: BLE001
        return f"build_conversation lỗi: {type(e).__name__}"
    toks = (len(dumps(messages)) + len(dumps(tools))) / CHARS_PER_TOKEN
    if toks > MAX_TOKENS:
        return "quá dài"
    s["_tokens"] = round(toks)
    return None


def fold(t):
    t = unicodedata.normalize("NFD", t.lower()).replace("đ", "d")
    return "".join(ch for ch in t if unicodedata.category(ch) != "Mn")


# ---------- giám khảo ----------

JUDGE_SYS = (
    "Bạn là giám khảo dữ liệu huấn luyện cho trợ lý giọng nói tiếng Việt gọi tool. Bạn nhận ngữ cảnh, schema tool, lịch "
    "sử, câu người dùng vừa nói, và chuỗi call của trợ lý kèm kết quả từng call. Trợ lý phải tuân các quy tắc:\n<<<\n"
    + SYSTEM.replace("\n\nNgữ cảnh: ", "") + "\n>>>\n"
    "Thêm: ID trong call ghi phải lấy từ kết quả tool trước đó hoặc lịch sử. Hỏi lại (sys.ask_missing_info) là call cuối, "
    "params đúng 1 phần tử; chỉ hỏi khi thật sự không xác định được (vd nhiều mục khớp ngang nhau); nếu xác định được "
    "duy nhất thì phải làm luôn, không hỏi.\n"
    "Hãy kiểm thật kỹ: (1) chuỗi call có đúng và đủ theo câu người dùng và kết quả tool không: nhánh điều kiện đúng chưa, "
    "lọc đúng tập mục chưa (không dư, không thiếu), đủ số mục chưa, tham số (số tiền, giờ, ngày tính từ current_time, "
    "nội dung) đúng chưa, có call thừa hay tham số tuỳ chọn tự thêm không; (2) đáp án có DUY NHẤT không, hay câu nói mơ hồ "
    "đến mức cách làm khác cũng hợp lý; (3) kết quả tool có nhất quán, hợp lý không; (4) câu người dùng có tự nhiên như "
    "người Việt nói thật không.\n"
    "Trả về đúng 1 object JSON: {\"issues\": [\"...\"], \"verdict\": \"ok\" hoặc \"bad\"}. verdict bad nếu có lỗi ở "
    "(1), (2) hoặc (3); câu hơi gượng ở (4) thì vẫn ok nhưng ghi vào issues.")


def judge_prompt(base, s):
    names = {c["name"] for c in s["label"]["tool_calls"]} | {c["arguments"].get("tool_name") for c in s["label"]["tool_calls"]
                                                             if c["name"] == ASK}
    tools = [compact_tool(base.specs[n]) for n in sorted(names) if n in base.specs]
    steps = [{"call": c, "result": r} for c, r in zip(s["label"]["tool_calls"], s["label"]["tool_results"])]
    return ("Ngữ cảnh: " + dumps(ctx_view(s["context"])) + "\n\nSchema các tool được gọi:\n" +
            "\n".join(dumps(t) for t in tools) + "\n\nLịch sử: " + dumps(s.get("history") or []) +
            "\n\nNgười dùng nói: " + s["audio_text"] + "\n\nChuỗi call của trợ lý:\n" + "\n".join(dumps(x) for x in steps))


# ---------- API ----------

class Api:
    """Theo via_api của translate.py: API kiểu OpenAI, LLM_API_URL / LLM_API_KEY, giãn request theo --rps."""

    def __init__(self, a):
        self.url, self.key, self.model, self.rps = os.environ.get("LLM_API_URL", a.api_url), os.environ["LLM_API_KEY"], a.model, a.rps
        self.lock, self.slot = threading.Lock(), [time.monotonic()]

    def post(self, system, user, temperature):
        body = {"model": self.model, "temperature": temperature, "max_tokens": 8192, "stream": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        err = None
        for attempt in range(6):
            with self.lock:
                wait = self.slot[0] - time.monotonic()
                self.slot[0] = max(self.slot[0], time.monotonic()) + 1 / self.rps
            if wait > 0:
                time.sleep(wait)
            try:
                req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={
                    "authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    o = json.load(r)
                return o["choices"][0]["message"]["content"] or "", o.get("usage") or {}
            except Exception as e:  # noqa: BLE001  mạng, 429, 5xx: thử lại có giãn cách
                err = f"{type(e).__name__}: {str(e)[:200]}"
                time.sleep(2 ** attempt)
        raise RuntimeError(f"API lỗi sau 6 lần: {err}")


def parse_json(text):
    t = strip_fence(text)
    i, j = t.find("{"), t.rfind("}")
    return json.loads(t[i:j + 1])


def run_job(base, api, job):
    rng = random.Random(job["key"])
    system, user, ctx = gen_prompt(base, job, rng)
    rec = {"job": job, "usage": []}
    try:
        text, u = api.post(system, user, 0.9)
        rec["usage"].append(u)
        o = parse_json(text)
        s = {"id": job["key"], "audio_text": o.get("audio_text"), "context": ctx, "history": o.get("history") or [],
             "label": {"tool_calls": o.get("tool_calls") or [], "tool_results": o.get("tool_results") or []},
             "synth": {"group": job["group"], "subtype": job["subtype"], "seed": base.rows[job["seed"]]["id"],
                       "focus": job["focus"], "plan": o.get("plan"),
                       **{k: job[k] for k in ("n_y", "vi_tri") if k in job}}}
    except (json.JSONDecodeError, ValueError, AttributeError, TypeError) as e:
        rec["reason"] = f"JSON hỏng: {type(e).__name__}"
        return rec
    except RuntimeError as e:
        rec["reason"] = str(e)
        return rec
    rec["sample"] = s
    try:
        rec["reason"] = validate(base, s, job)
    except Exception as e:  # noqa: BLE001  mẫu bịa có thể sai kiểu ở bất cứ đâu
        rec["reason"] = f"sai cấu trúc: {type(e).__name__}"
    if rec["reason"]:
        return rec
    try:
        for attempt in range(2):  # giám khảo đôi khi trả JSON hỏng: hỏi lại 1 lần
            text, u = api.post(JUDGE_SYS, judge_prompt(base, s), 0)
            rec["usage"].append(u)
            try:
                rec["judge"] = parse_json(text)
                break
            except (json.JSONDecodeError, ValueError):
                if attempt:
                    raise
        if rec["judge"].get("verdict") != "ok":
            rec["reason"] = "giám khảo chê"
    except (json.JSONDecodeError, ValueError, RuntimeError) as e:
        rec["reason"] = f"giám khảo lỗi: {type(e).__name__}"
    return rec


def make_jobs(base, a):
    rng = random.Random(f"synth-{a.tag}")
    jobs = []
    for g in a.groups:
        focus = FOCUS[g][:]
        rng.shuffle(focus)
        for n in range(a.per_group):
            sub = pick(rng, SUB[g])[0] if g in SUB else "-"
            jobs.append({"key": f"{a.tag}_{g}_{n}", "group": g, "subtype": sub, "focus": focus[n % len(focus)],
                         "seed": rng.randrange(len(base.rows)), "history": rng.random() < .25})
            if g == "lam_truoc_hoi_sau":
                jobs[-1].update(n_y=2 if rng.random() < .65 else 3, vi_tri="dau" if rng.random() < .5 else "cuoi")
    return jobs


def finalize(base, raw, a):
    """Mẫu đạt -> synth_<tag>.jsonl, mỗi nhóm tối đa --target, giữ tỉ lệ subtype theo SUB."""
    good, seen = {}, {fold(r["audio_text"]) for r in base.rows}
    for rec in raw:
        if not rec.get("reason") and rec.get("sample"):
            # kiểm lại bằng bộ kiểm hiện tại (thêm luật sau khi sinh không cần gọi API lại), bỏ câu trùng
            e = validate(base, rec["sample"], rec["job"])
            if e or fold(rec["sample"]["audio_text"]) in seen:
                rec["reason"] = f"kiểm lại: {e}" if e else "trùng câu"
                continue
            seen.add(fold(rec["sample"]["audio_text"]))
            good.setdefault(rec["job"]["group"], []).append(rec["sample"])
    out = []
    for g in a.groups:
        xs = good.get(g, [])
        if g in SUB and a.target:
            by = {s_: [x for x in xs if x["synth"]["subtype"] == s_] for s_, _, _ in SUB[g]}
            want = {s_: round(w * a.target) for s_, w, _ in SUB[g]}
            pickd = [x for s_ in by for x in by[s_][:want[s_]]]
            rest = [x for x in xs if x not in pickd]
            xs = pickd + rest[:max(0, a.target - len(pickd))]
        xs = xs[:a.target or None]
        for n, s in enumerate(xs, start=1):
            s = {**s, "id": f"synth_{g}_{n}"}
            s.pop("_tokens", None)
            out.append(s)
    path = OUT / f"synth_{a.tag}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for s in out:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"{len(out)} mẫu -> {path} | {dict(Counter(s['synth']['group'] for s in out))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-ai/deepseek-v4.1-flash-1017")
    ap.add_argument("--api-url", default="https://api-sf1-cdn.deploy.com/api/v1/chat/completions")
    ap.add_argument("--rps", type=float, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--per-group", type=int, default=4)
    ap.add_argument("--target", type=int, default=0, help="số mẫu tối đa mỗi nhóm khi ghi synth_<tag>.jsonl, 0 = hết")
    ap.add_argument("--tag", default="trial")
    ap.add_argument("--groups", default=",".join(list(GROUPS)[:5]), help="các nhóm sinh, cách nhau dấu phẩy")
    ap.add_argument("--finalize-only", action="store_true", help="không gọi API: kiểm lại raw và ghi lại synth_<tag>.jsonl")
    a = ap.parse_args()
    a.groups = a.groups.split(",")
    assert set(a.groups) <= set(GROUPS), a.groups

    base = Base()
    OUT.mkdir(parents=True, exist_ok=True)
    raw_path = OUT / f"raw_{a.tag}.jsonl"
    raw = read_jsonl(raw_path) if raw_path.exists() else []
    done = {r["job"]["key"] for r in raw if not str(r.get("reason", "")).startswith("API lỗi")}
    raw = [r for r in raw if r["job"]["key"] in done]
    jobs = [] if a.finalize_only else [j for j in make_jobs(base, a) if j["key"] not in done]
    print(f"{len(jobs)} job cần chạy, {len(done)} đã có", flush=True)
    api, lock = (None if a.finalize_only else Api(a)), threading.Lock()
    with open(raw_path, "w", encoding="utf-8") as f:
        for r in raw:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for k, rec in enumerate(ex.map(lambda j: run_job(base, api, j), jobs), start=1):
                with lock:
                    raw.append(rec)
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                if k % 20 == 0 or k == len(jobs):
                    print(f"  {k}/{len(jobs)} | đạt {sum(not r.get('reason') for r in raw)}", flush=True)
    finalize(base, raw, a)
    with open(raw_path, "w", encoding="utf-8") as f:  # ghi lại lý do loại của bước kiểm lại
        for r in raw:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    why = Counter((r["job"]["group"], (r.get("reason") or "đạt").split(":")[0]) for r in raw)
    for (g, w), n in sorted(why.items()):
        print(f"  {g:20s} {w:45s} {n}")
    u = Counter()
    for r in raw:
        for x in r.get("usage", []):
            u.update({k: v for k, v in x.items() if isinstance(v, int)})
    print("token:", dict(u))


if __name__ == "__main__":
    main()
