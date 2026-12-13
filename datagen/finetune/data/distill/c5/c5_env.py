"""c5 bước 1 (c4 thế hệ 2): env cho 11 app public-only, dùng lại gen_app của c4/make_env.py (không đọc gì của public ngoài catalog).

    python -X utf8 finetune/data/distill/c5/c5_env.py --n 1150

Khác c4: mẫu nền chỉ lấy TRAIN không thuộc 200 val (train.jsonl, không phải train_sft có lẫn val); giữ gần hết app quen của
mẫu nền (~8-10 app/mẫu); app chính bốc theo trọng số lead (ecommerce, train_bus, grocery, parking, event nặng nhất);
history mở đầu = đoạn cuối history thật của mẫu nền (state.json của TRAIN là state sau history nên vẫn khớp);
kho tên thực thể nới rộng. Ra root/public_test/public_test_environment/public_c5_NNNN và envs.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "c4"))
import make_env as m4  # noqa: E402

REPO = HERE.parents[3]
DATA = Path(os.environ.get("ZAIC_TRAIN_ROOT") or REPO.parent / "data" / "train+public_test")
ENV_OUT = HERE / "root" / "public_test" / "public_test_environment"
NEW = m4.NEW
WEIGHT = {"ecommerce": 3, "train_bus_tickets": 3, "grocery": 3, "parking": 3, "event_tickets": 3, "recipes": 2, "stocks": 2,
          "public_transit": 2, "pantry": 2, "habit_tracker": 1, "translator": 1}
PRIORITY = ["contacts", "smart_home", "calendar", "banking", "chat_ott"]

# nới kho tên (gen_app đọc các list module-level của m4)
m4.ECOM += [("Máy sấy tóc Philips BHD308", 590000, "Philips VN", "gia dụng"), ("Robot hút bụi Xiaomi E10", 3290000, "Xiaomi Store", "gia dụng"),
            ("Loa bluetooth JBL Go 3", 890000, "JBL Official", "điện tử"), ("Đồng hồ thông minh Amazfit Bip 5", 1690000, "Amazfit VN", "điện tử"),
            ("Bàn chải điện Oral-B Vitality", 650000, "Watsons", "làm đẹp"), ("Son dưỡng Vaseline 7g", 75000, "Guardian", "làm đẹp"),
            ("Nồi cơm điện Toshiba 1.8L", 1290000, "Toshiba", "gia dụng"), ("Ổ cắm thông minh TP-Link Tapo P100", 199000, "TP-Link", "điện tử"),
            ("Dép Crocs Classic", 990000, "Crocs VN", "thời trang"), ("Áo khoác gió Uniqlo", 784000, "Uniqlo", "thời trang"),
            ("Sữa Similac 400g", 489000, "Con Cưng", "mẹ và bé"), ("Khăn ướt Bobby 100 tờ", 45000, "Bobby Official", "mẹ và bé"),
            ("Sách Tuổi trẻ đáng giá bao nhiêu", 80000, "Nhã Nam", "sách"), ("Sách Cây cam ngọt của tôi", 108000, "Nhã Nam", "sách"),
            ("Vợt cầu lông Yonex Astrox 01", 690000, "Yonex VN", "thể thao"), ("Bóng đá Động Lực UHV 2.07", 420000, "Động Lực", "thể thao")]
m4.GROC += [("Nước tương Maggi 700ml", 32000, "chai", "gia vị"), ("Hạt nêm Knorr 400g", 45000, "gói", "gia vị"),
            ("Bánh phở tươi 500g", 15000, "gói", "đồ khô"), ("Bún tươi 1kg", 20000, "kg", "đồ khô"),
            ("Xoài cát Hoà Lộc 1kg", 65000, "kg", "trái cây"), ("Thanh long ruột đỏ 1kg", 38000, "kg", "trái cây"),
            ("Sườn non heo 500g", 105000, "khay", "thịt"), ("Mực ống 500g", 145000, "khay", "hải sản"),
            ("Bông cải xanh 500g", 35000, "cây", "rau"), ("Nấm kim châm 150g", 12000, "gói", "rau"),
            ("Cà phê G7 hộp 18 gói", 52000, "hộp", "đồ uống"), ("Trà xanh Không Độ 455ml lốc 6", 54000, "lốc", "đồ uống"),
            ("Sữa đặc Ông Thọ 380g", 27000, "lon", "sữa"), ("Phô mai Con Bò Cười 8 miếng", 38000, "hộp", "sữa")]
m4.STOCKS += [("VPB", "VPBank", 19800), ("STB", "Sacombank", 33500), ("DGC", "Hoá chất Đức Giang", 112000),
              ("POW", "PV Power", 12300), ("VRE", "Vincom Retail", 18900), ("BID", "BIDV", 47600), ("CTG", "VietinBank", 35200),
              ("PLX", "Petrolimex", 39400), ("HVN", "Vietnam Airlines", 27100), ("DXG", "Đất Xanh", 16800)]
m4.EVENTS += [("Liveshow Sơn Tùng M-TP", "ca nhạc"), ("Đêm nhạc Trịnh Công Sơn", "ca nhạc"), ("Concert Hoàng Thuỳ Linh", "ca nhạc"),
              ("Kịch Lôi Vũ", "kịch"), ("Giải bóng rổ VBA chung kết", "thể thao"), ("Hội chợ sách mùa thu", "hội chợ"),
              ("Xiếc Làng Tôi", "nghệ thuật truyền thống"), ("Đêm nhạc jazz Quyền Văn Minh", "ca nhạc"),
              ("Triển lãm ảnh Hà Nội xưa", "triển lãm"), ("Workshop làm gốm", "workshop")]
m4.BUS_OPS += ["Futa", "Thuận Thảo", "Văn Minh", "Toàn Thắng", "Limousine Xuân Tráng"]
m4.TRAIN_OPS += ["Tàu SE9", "Tàu SE21", "Tàu SNT2", "Tàu NA1"]
m4.RECIPES += [
    ("Bún chả Hà Nội", 4, ["bún", "thịt nướng"], [("Thịt ba chỉ", 500, "gram"), ("Bún tươi", 1, "kg"), ("Nước mắm", 3, "thìa")]),
    ("Gỏi cuốn tôm thịt", 3, ["cuốn", "món nhanh"], [("Tôm sú", 300, "gram"), ("Bánh tráng", 12, "lá"), ("Rau sống", 200, "gram")]),
    ("Cơm chiên dương châu", 2, ["cơm", "món nhanh"], [("Cơm nguội", 2, "bát"), ("Trứng gà", 2, "quả"), ("Lạp xưởng", 1, "cây")]),
    ("Canh chua sườn non", 4, ["canh", "sườn"], [("Sườn non heo", 500, "gram"), ("Cà chua", 2, "quả"), ("Me", 50, "gram")]),
    ("Mực xào chua ngọt", 2, ["hải sản", "xào"], [("Mực ống", 400, "gram"), ("Dứa", 0.5, "quả"), ("Hành tây", 1, "củ")]),
]
m4.HABITS += ["Không dùng điện thoại sau 10 giờ tối", "Tập plank 3 phút", "Đạp xe đi làm", "Tưới cây", "Học đàn 15 phút"]


def hist_suffix(hist, n, ok_apps):
    """n mục cuối của history thật (bắt đầu ở lượt user), chỉ khi mọi call trong đó thuộc app được giữ."""
    h = hist[len(hist) - n:] if n else []
    if not h or h[0].get("role") != "user":
        return []
    for t in h:
        for c in t.get("tool_calls") or []:
            if c["name"].split(".")[0] not in ok_apps:
                return []
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1150)
    ap.add_argument("--seed", default="c5")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    cat = json.load(open(HERE / "root" / "public_test" / "public_test_tools_catalog.json", encoding="utf-8"))
    tools = {x["id"]: [t["name"] for t in x["tools"]] for x in cat["apps"]}
    seen_ok = set(tools) - set(NEW) - {"sys"} - m4.UNSEEN
    val = set(json.load(open(REPO.parent / "configs" / "splits" / "validation_ids.json", encoding="utf-8")))
    rows = [r for r in map(json.loads, open(DATA / "train" / "train.jsonl", encoding="utf-8")) if r["id"] not in val]
    assert len(rows) == 1345 and not {r["id"] for r in rows} & val
    ENV_OUT.mkdir(parents=True, exist_ok=True)
    foci = [f for f in NEW for _ in range(WEIGHT[f])]
    with open(HERE / "envs.jsonl", "w", encoding="utf-8") as f:
        for i in range(a.n):
            focus = foci[i % len(foci)]
            b = rng.choice(rows)
            st = json.load(open(DATA / "train" / "train_environment" / b["id"] / "state.json", encoding="utf-8"))
            have = [x for x in b["context"]["installed_apps"] if x in seen_ok and x in st]
            hist_apps = {c["name"].split(".")[0] for t in b["history"] for c in t.get("tool_calls") or []}
            keep = [x for x in have if x in hist_apps or x in PRIORITY or x in m4.AFFINITY[focus]]
            rest = [x for x in have if x not in keep]
            seen = keep + rng.sample(rest, min(len(rest), max(0, rng.randint(6, 9) - len(keep))))
            new = [focus]
            if rng.random() < .5 and focus in m4.NEW_PAIR:
                new.append(rng.choice(m4.NEW_PAIR[focus]))
            if rng.random() < .4:
                new.append(rng.choice([x for x in NEW if x not in new]))
            now = datetime.fromisoformat(b["context"]["current_time"]).replace(tzinfo=None)
            city = b["context"]["user_profile"].get("city")
            if city not in m4.CITY:
                city = rng.choice(list(m4.CITY))
            apps = rng.sample(seen + new, len(seen + new))
            sid = f"public_c5_{i + 1:04d}"
            n_hist = rng.choices([0, 2, 4, 6], [.5, .22, .18, .1])[0]
            hist = hist_suffix(b["history"], min(n_hist, len(b["history"]) // 2 * 2), set(apps) | {"sys"})
            state = {x: (st[x] if x in st and x not in NEW else m4.gen_app(x, rng, now, city)) for x in apps}
            state["_meta"] = {"question_id": sid, "current_time": b["context"]["current_time"],
                              "tools": sorted(t for x in apps for t in tools[x])}
            d = ENV_OUT / sid
            d.mkdir(exist_ok=True)
            json.dump(state, open(d / "state.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            ctx = {**{k: v for k, v in b["context"].items() if k != "installed_apps"},
                   "installed_apps": {x: {"tools": tools[x]} for x in apps}}
            f.write(json.dumps({"id": sid, "context": ctx, "focus": focus, "new_apps": new, "base_id": b["id"], "hist": hist},
                               ensure_ascii=False) + "\n")
    print(a.n, "env ->", ENV_OUT)


if __name__ == "__main__":
    main()
