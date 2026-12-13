"""MASSIVE vi-VN: câu lệnh trợ lý khẩu ngữ tiếng Việt. Bộ gốc chỉ có intent và slot, nên tự dựng tool cho mỗi intent:
tham số = slot hay gặp của intent đó, bắt buộc = slot có mặt ở >= 60% mẫu.
- exec: gọi tool của intent với slot làm tham số, giữ nguyên chữ người dùng nói.
- ask: mẫu thiếu slot bắt buộc -> hỏi slot đó.
- oos: intent hỏi đáp chung (không có tool), hoặc gỡ app của intent khỏi danh sách cài đặt.
App id đặt khác app của ZAIC để model không nhầm với tool thật của cuộc thi.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

from common import RAW, fn

APPS = {"clock": "Đồng hồ", "speaker": "Loa", "planner": "Lịch hẹn", "recipes": "Công thức nấu ăn",
        "world_clock": "Giờ thế giới", "mail": "Hộp thư", "smart_devices": "Thiết bị thông minh", "lists": "Danh sách",
        "music_player": "Trình phát nhạc", "news_feed": "Tin tức", "media": "Giải trí", "finance": "Tài chính",
        "discover": "Gợi ý", "social": "Mạng xã hội", "takeaway": "Đồ ăn mang về", "transport": "Di chuyển",
        "forecast": "Dự báo thời tiết"}

TOOLS = {  # intent -> (app, tool, mô tả)
    "alarm_query": ("clock", "list_alarms", "Xem các báo thức đã đặt [read]"),
    "alarm_remove": ("clock", "delete_alarm", "Xoá báo thức [write]"),
    "alarm_set": ("clock", "set_alarm", "Đặt báo thức [write]"),
    "audio_volume_down": ("speaker", "volume_down", "Giảm âm lượng [write]"),
    "audio_volume_mute": ("speaker", "mute", "Tắt tiếng [write]"),
    "audio_volume_other": ("speaker", "set_volume", "Chỉnh âm lượng [write]"),
    "audio_volume_up": ("speaker", "volume_up", "Tăng âm lượng [write]"),
    "calendar_query": ("planner", "list_events", "Xem lịch hẹn [read]"),
    "calendar_remove": ("planner", "delete_event", "Xoá lịch hẹn [write]"),
    "calendar_set": ("planner", "add_event", "Thêm lịch hẹn hoặc nhắc nhở [write]"),
    "cooking_recipe": ("recipes", "find_recipe", "Tìm công thức nấu món ăn [read]"),
    "datetime_convert": ("world_clock", "convert_time", "Đổi giờ giữa các múi giờ [read]"),
    "datetime_query": ("world_clock", "get_time", "Xem giờ, ngày hiện tại ở một nơi [read]"),
    "email_addcontact": ("mail", "add_contact", "Thêm địa chỉ email vào danh bạ thư [write]"),
    "email_query": ("mail", "list_emails", "Xem thư đã nhận [read]"),
    "email_querycontact": ("mail", "get_contact", "Xem thông tin liên hệ [read]"),
    "email_sendemail": ("mail", "send_email", "Gửi email [write]"),
    "iot_cleaning": ("smart_devices", "start_cleaning", "Bật thiết bị dọn dẹp [write]"),
    "iot_coffee": ("smart_devices", "make_coffee", "Pha cà phê bằng máy pha [write]"),
    "iot_hue_lightchange": ("smart_devices", "set_light_color", "Đổi màu đèn [write]"),
    "iot_hue_lightdim": ("smart_devices", "dim_light", "Giảm độ sáng đèn [write]"),
    "iot_hue_lightoff": ("smart_devices", "light_off", "Tắt đèn [write]"),
    "iot_hue_lighton": ("smart_devices", "light_on", "Bật đèn [write]"),
    "iot_hue_lightup": ("smart_devices", "brighten_light", "Tăng độ sáng đèn [write]"),
    "iot_wemo_off": ("smart_devices", "plug_off", "Tắt ổ cắm thông minh [write]"),
    "iot_wemo_on": ("smart_devices", "plug_on", "Bật ổ cắm thông minh [write]"),
    "lists_createoradd": ("lists", "add_item", "Tạo danh sách hoặc thêm mục vào danh sách [write]"),
    "lists_query": ("lists", "get_list", "Xem danh sách [read]"),
    "lists_remove": ("lists", "remove_item", "Xoá danh sách hoặc mục trong danh sách [write]"),
    "music_dislikeness": ("music_player", "dislike", "Đánh dấu không thích bài đang phát [write]"),
    "music_likeness": ("music_player", "like", "Lưu sở thích âm nhạc [write]"),
    "music_query": ("music_player", "now_playing", "Xem thông tin bài đang phát [read]"),
    "music_settings": ("music_player", "set_mode", "Chỉnh chế độ phát: lặp, trộn bài [write]"),
    "news_query": ("news_feed", "get_news", "Đọc tin tức [read]"),
    "play_audiobook": ("media", "play_audiobook", "Phát sách nói [write]"),
    "play_game": ("media", "play_game", "Mở trò chơi [write]"),
    "play_music": ("media", "play_music", "Phát nhạc [write]"),
    "play_podcasts": ("media", "play_podcast", "Phát podcast [write]"),
    "play_radio": ("media", "play_radio", "Mở radio [write]"),
    "qa_currency": ("finance", "get_exchange_rate", "Xem tỷ giá tiền tệ [read]"),
    "qa_stock": ("finance", "get_stock_price", "Xem giá cổ phiếu [read]"),
    "recommendation_events": ("discover", "suggest_events", "Gợi ý sự kiện [read]"),
    "recommendation_locations": ("discover", "suggest_places", "Gợi ý địa điểm, cửa hàng [read]"),
    "recommendation_movies": ("discover", "suggest_movies", "Gợi ý phim [read]"),
    "social_post": ("social", "post", "Đăng bài hoặc gửi phản hồi lên mạng xã hội [write]"),
    "social_query": ("social", "get_updates", "Xem cập nhật trên mạng xã hội [read]"),
    "takeaway_order": ("takeaway", "order", "Đặt đồ ăn mang về [write]"),
    "takeaway_query": ("takeaway", "order_status", "Xem trạng thái đơn đồ ăn [read]"),
    "transport_query": ("transport", "get_route", "Xem lịch chạy, đường đi của phương tiện [read]"),
    "transport_taxi": ("transport", "book_taxi", "Đặt taxi [write]"),
    "transport_ticket": ("transport", "book_ticket", "Đặt vé tàu xe [write]"),
    "transport_traffic": ("transport", "get_traffic", "Xem tình hình giao thông [read]"),
    "weather_query": ("forecast", "get_weather", "Xem thời tiết [read]"),
}
NO_TOOL = {"general_quirky", "general_joke", "general_greet", "qa_factoid", "qa_definition", "qa_maths", "cooking_query"}
# bộ gốc không có slot nội dung (thư, bài đăng): call sẽ thiếu nội dung, ngược luật 7 của ZAIC, nên không lấy mẫu
NO_CONTENT = {"email_sendemail", "social_post"}
TIME_SLOTS ={"date", "time", "timeofday", "general_frequency"}
SLOT_RE = re.compile(r"\[(\w+) : ([^\]]+)\]")
TARGET = {"exec": 3800, "ask": 1200, "oos": 600}


def slot_desc(slot: str) -> str:
    if slot in TIME_SLOTS:
        return f"{slot.replace('_', ' ')}, ghi đúng như người dùng nói"
    return slot.replace("_", " ")


def build_tools(rows):
    n, seen = Counter(), defaultdict(Counter)
    for r in rows:
        n[r["intent"]] += 1
        for s in {s for s, _ in SLOT_RE.findall(r["annot_utt"])}:
            seen[r["intent"]][s] += 1
    tools, req = {}, {}
    for intent, (app, name, desc) in TOOLS.items():
        params = [s for s, c in seen[intent].most_common() if c / n[intent] >= 0.05]
        req[intent] = [s for s in params if seen[intent][s] / n[intent] >= 0.6]
        tools[intent] = fn(f"{app}.{name}", desc, {"type": "object", "required": req[intent],
                           "properties": {s: {"type": "string", "description": slot_desc(s)} for s in params}})
    return tools, req


def convert(rng):
    rows = [json.loads(line) for line in open(RAW / "massive" / "vi-VN.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r["partition"] == "train"]
    tools, req = build_tools(rows)
    by_app = defaultdict(list)
    for intent, t in tools.items():
        by_app[TOOLS[intent][0]].append(t)
    rng.shuffle(rows)
    out, count = [], Counter()

    def sample(r, cls, steps, gold_app):
        others = [a for a in APPS if a != gold_app]
        apps = rng.sample(others, rng.randint(3, 6)) + ([gold_app] if gold_app and cls != "oos_removed" else [])
        rng.shuffle(apps)
        count[cls.split("_")[0]] += 1
        return {"id": f"massive_{r['id']}", "source": "massive", "lang": "vi", "apps": {a: APPS[a] for a in apps},
                "tools": [t for a in apps for t in by_app[a]], "history": [], "user": r["utt"], "steps": steps}

    for r in rows:
        intent = r["intent"]
        if intent in NO_TOOL:
            if count["oos"] < TARGET["oos"] // 2:
                out.append(sample(r, "oos", [("oos",)], None))
            continue
        if intent not in tools or intent in NO_CONTENT or len(r["utt"]) < 8:
            continue
        t = tools[intent]["function"]
        args = {}
        for s, v in SLOT_RE.findall(r["annot_utt"]):
            if s in t["parameters"]["properties"]:
                args.setdefault(s, v.strip())
        missing = [s for s in req[intent] if s not in args]
        app = TOOLS[intent][0]
        if missing:
            if count["ask"] < TARGET["ask"]:
                out.append(sample(r, "ask", [("ask", t["name"], missing[0])], app))
        elif count["oos"] < TARGET["oos"] and rng.random() < 0.08:
            out.append(sample(r, "oos_removed", [("oos",)], app))
        elif count["exec"] < TARGET["exec"]:
            out.append(sample(r, "exec", [("call", t["name"], args, {"ok": True})], app))
    return out
