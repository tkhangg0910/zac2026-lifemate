"""c4 bước 1: tự sinh môi trường cho 11 app chỉ có ở public_test (không đọc state public).

    python -X utf8 finetune/data/distill/c4/make_env.py --n 1400

Mỗi env: ngữ cảnh + state các app đã thấy (contacts, sms, calendar...) lấy từ 1 mẫu train_sft thật (train_environment),
cộng 1 app mới chính (xoay vòng đều 11 app) và 0-2 app mới phụ, state app mới sinh bằng code dưới đây.
Ra root/public_test/public_test_environment/public_c4_NNNN/state.json (id tiền tố public_ để normaliser của harness
tìm state như lúc chấm) và envs.jsonl (khung mẫu: id, context, focus).
"""
from __future__ import annotations

import argparse
import json
import os
import random
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
DATA = Path(os.environ.get("ZAIC_TRAIN_ROOT") or REPO.parent / "data" / "train+public_test")
ENV_OUT = HERE / "root" / "public_test" / "public_test_environment"
NEW = ["ecommerce", "event_tickets", "grocery", "habit_tracker", "pantry", "parking", "public_transit", "recipes",
       "stocks", "train_bus_tickets", "translator"]
UNSEEN = set(json.load(open(REPO / "baseline" / "splits" / "unseen_apps.json", encoding="utf-8"))["apps"])
# app đã thấy nên đi kèm từng app mới (để có mẫu ghép app)
AFFINITY = {
    "ecommerce": ["ewallet", "banking", "chat_ott", "sms", "reminders", "contacts", "notes"],
    "event_tickets": ["calendar", "contacts", "sms", "chat_ott", "reminders", "ewallet", "maps"],
    "grocery": ["shopping_list", "notes", "reminders", "ewallet", "chat_ott"],
    "habit_tracker": ["reminders", "alarm", "tasks", "notes", "calendar"],
    "pantry": ["shopping_list", "notes", "reminders", "chat_ott"],
    "parking": ["maps", "calendar", "reminders", "ride_hailing", "sms"],
    "public_transit": ["maps", "calendar", "alarm", "reminders", "chat_ott", "ride_hailing"],
    "recipes": ["shopping_list", "notes", "reminders", "chat_ott", "calendar"],
    "stocks": ["notes", "reminders", "banking", "chat_ott", "email"],
    "train_bus_tickets": ["calendar", "reminders", "sms", "chat_ott", "weather", "contacts", "alarm"],
    "translator": ["chat_ott", "sms", "notes", "email", "contacts"],
}
NEW_PAIR = {"grocery": ["pantry", "recipes"], "pantry": ["grocery", "recipes"], "recipes": ["pantry", "grocery"],
            "parking": ["public_transit"], "public_transit": ["parking", "train_bus_tickets"],
            "event_tickets": ["parking", "public_transit"], "train_bus_tickets": ["event_tickets"],
            "ecommerce": ["grocery"], "stocks": ["translator"], "translator": ["ecommerce"], "habit_tracker": ["pantry"]}

# ---------- dữ liệu theo thành phố ----------
CITY = {
    "Hà Nội": {
        "lots": [("Bãi đỗ Hồ Gươm", "Đinh Tiên Hoàng", "Hoàn Kiếm"), ("Bãi xe Tràng Tiền Plaza", "24 Hai Bà Trưng", "Hoàn Kiếm"),
                 ("Hầm để xe Vincom Bà Triệu", "191 Bà Triệu", "Hai Bà Trưng"), ("Bãi đỗ Mỹ Đình", "Lê Đức Thọ", "Nam Từ Liêm"),
                 ("Bãi xe Royal City", "72 Nguyễn Trãi", "Thanh Xuân"), ("Bãi đỗ Times City", "458 Minh Khai", "Hai Bà Trưng"),
                 ("Bãi xe Lotte Center", "54 Liễu Giai", "Ba Đình"), ("Bãi đỗ Bệnh viện Bạch Mai", "78 Giải Phóng", "Đống Đa"),
                 ("Bãi xe Aeon Long Biên", "27 Cổ Linh", "Long Biên"), ("Bãi đỗ Cầu Giấy", "Trần Thái Tông", "Cầu Giấy")],
        "routes": [("32", "bus", ["Giáp Bát", "Kim Liên", "Cầu Giấy", "Đại học Quốc gia", "Nhổn"]),
                   ("09", "bus", ["Bờ Hồ", "Tràng Tiền", "Kim Mã", "Cầu Giấy", "Bến xe Mỹ Đình"]),
                   ("Metro 2A", "metro", ["Cát Linh", "La Thành", "Láng", "Thượng Đình", "Hà Đông", "Yên Nghĩa"]),
                   ("Metro 3", "metro", ["Nhổn", "Cầu Diễn", "Đại học Quốc gia", "Cầu Giấy", "Kim Mã", "Ga Hà Nội"]),
                   ("34", "bus", ["Bến xe Gia Lâm", "Long Biên", "Hàng Đậu", "Kim Mã", "Bến xe Mỹ Đình"]),
                   ("E01", "bus", ["Bến xe Mỹ Đình", "Phạm Hùng", "Láng Hạ", "Trần Duy Hưng", "Times City"])],
    },
    "TP.HCM": {
        "lots": [("Bãi xe Chợ Bến Thành", "Lê Lai", "Quận 1"), ("Hầm để xe Vincom Đồng Khởi", "72 Lê Thánh Tôn", "Quận 1"),
                 ("Bãi đỗ Saigon Centre", "65 Lê Lợi", "Quận 1"), ("Bãi xe Landmark 81", "720A Điện Biên Phủ", "Bình Thạnh"),
                 ("Bãi đỗ sân bay Tân Sơn Nhất", "Trường Sơn", "Tân Bình"), ("Bãi xe Crescent Mall", "101 Tôn Dật Tiên", "Quận 7"),
                 ("Bãi đỗ Nhà văn hoá Thanh Niên", "4 Phạm Ngọc Thạch", "Quận 1"), ("Bãi xe Aeon Tân Phú", "30 Bờ Bao Tân Thắng", "Tân Phú"),
                 ("Bãi đỗ Thảo Cầm Viên", "2 Nguyễn Bỉnh Khiêm", "Quận 1"), ("Bãi xe Gigamall", "240 Phạm Văn Đồng", "Thủ Đức")],
        "routes": [("Metro 1", "metro", ["Bến Thành", "Nhà hát Thành phố", "Ba Son", "Văn Thánh", "Thảo Điền", "Rạch Chiếc", "Suối Tiên"]),
                   ("19", "bus", ["Bến Thành", "Hàng Xanh", "Ngã tư Thủ Đức", "Đại học Quốc gia", "Suối Tiên"]),
                   ("01", "bus", ["Bến Thành", "Chợ Lớn", "Bến xe Chợ Lớn"]),
                   ("152", "bus", ["Khu dân cư Trung Sơn", "Bến Thành", "Lăng Cha Cả", "Sân bay Tân Sơn Nhất"]),
                   ("56", "bus", ["Chợ Lớn", "Đại học Bách khoa", "Hàng Xanh", "Bến xe Miền Đông"]),
                   ("08", "bus", ["Bến xe Quận 8", "Chợ Lớn", "Đại học Bách khoa", "Ngã tư Thủ Đức", "Đại học Quốc gia"])],
    },
    "Đà Nẵng": {
        "lots": [("Bãi xe cầu Rồng", "Bạch Đằng", "Hải Châu"), ("Bãi đỗ Vincom Ngô Quyền", "910A Ngô Quyền", "Sơn Trà"),
                 ("Bãi xe chợ Hàn", "119 Trần Phú", "Hải Châu"), ("Bãi đỗ biển Mỹ Khê", "Võ Nguyên Giáp", "Sơn Trà"),
                 ("Bãi xe sân bay Đà Nẵng", "Duy Tân", "Hải Châu"), ("Bãi đỗ Lotte Mart", "6 Nại Nam", "Hải Châu"),
                 ("Bãi xe Công viên Châu Á", "1 Phan Đăng Lưu", "Hải Châu")],
        "routes": [("R16", "bus", ["Bến xe Trung tâm", "Chợ Hàn", "Cầu Rồng", "Biển Mỹ Khê", "Sơn Trà"]),
                   ("05", "bus", ["Kim Liên", "Bến xe Trung tâm", "Chợ Cồn", "Sân bay Đà Nẵng"]),
                   ("LK01", "bus", ["Bến xe Trung tâm", "Ngũ Hành Sơn", "Hội An"]),
                   ("R6", "bus", ["Chợ Hàn", "Đại học Bách khoa", "Hoà Khánh", "Kim Liên"])],
    },
    "Huế": {
        "lots": [("Bãi xe Đại Nội", "23 Tháng 8", "Thuận Thành"), ("Bãi đỗ chợ Đông Ba", "Trần Hưng Đạo", "Phú Hoà"),
                 ("Bãi xe Vincom Huế", "50A Hùng Vương", "Phú Nhuận"), ("Bãi đỗ ga Huế", "2 Bùi Thị Xuân", "Phường Đúc"),
                 ("Bãi xe Bệnh viện Trung ương Huế", "16 Lê Lợi", "Vĩnh Ninh")],
        "routes": [("B1", "bus", ["Bến xe phía Nam", "Ga Huế", "Đại học Sư phạm", "Chợ Đông Ba", "Bến xe phía Bắc"]),
                   ("B4", "bus", ["Chợ Đông Ba", "Đại Nội", "Kim Long", "Chùa Thiên Mụ"]),
                   ("B7", "bus", ["Bến xe phía Nam", "Aeon Huế", "Thuận An"])],
    },
    "Cần Thơ": {
        "lots": [("Bãi xe bến Ninh Kiều", "Hai Bà Trưng", "Ninh Kiều"), ("Bãi đỗ Vincom Xuân Khánh", "209 30 Tháng 4", "Ninh Kiều"),
                 ("Bãi xe chợ Cái Khế", "Trần Văn Khéo", "Ninh Kiều"), ("Bãi đỗ sân bay Cần Thơ", "Võ Văn Kiệt", "Bình Thuỷ"),
                 ("Bãi xe Đại học Cần Thơ", "3 Tháng 2", "Ninh Kiều")],
        "routes": [("01", "bus", ["Bến xe Trung tâm", "Đại học Cần Thơ", "Bến Ninh Kiều", "Cái Khế"]),
                   ("02", "bus", ["Bến Ninh Kiều", "Chợ Xuân Khánh", "Sân bay Cần Thơ"]),
                   ("05", "bus", ["Bến xe Trung tâm", "Cái Răng", "Chợ nổi Cái Răng"])],
    },
}
TRAVEL = {"Hà Nội": ["Hải Phòng", "Lào Cai", "Vinh", "Huế", "Đà Nẵng", "Ninh Bình", "Hạ Long", "Thanh Hoá"],
          "TP.HCM": ["Đà Lạt", "Nha Trang", "Vũng Tàu", "Cần Thơ", "Phan Thiết", "Đà Nẵng", "Quy Nhơn"],
          "Đà Nẵng": ["Huế", "Hội An", "Quảng Ngãi", "Nha Trang", "Hà Nội", "Quy Nhơn"],
          "Huế": ["Đà Nẵng", "Quảng Bình", "Vinh", "Hà Nội", "Hội An"],
          "Cần Thơ": ["TP.HCM", "Châu Đốc", "Cà Mau", "Rạch Giá", "Sóc Trăng"]}
BUS_OPS = ["Phương Trang", "Hoàng Long", "Thành Bưởi", "Kumho Samco", "Sao Việt", "Hải Vân", "Mai Linh", "Hưng Long"]
TRAIN_OPS = ["Tàu SE1", "Tàu SE3", "Tàu SE5", "Tàu SE7", "Tàu SE19", "Tàu TN1", "Tàu SPT2", "Tàu HP1", "Tàu LC3"]

ECOM = [("Tai nghe bluetooth Sony WH-CH520", 1190000, "Sony Official", "điện tử"), ("Tai nghe nhét tai Xiaomi Buds 4", 690000, "Xiaomi Store", "điện tử"),
        ("Sạc dự phòng Anker 10000mAh", 450000, "Anker VN", "điện tử"), ("Cáp sạc USB-C Ugreen 1m", 95000, "Ugreen", "điện tử"),
        ("Chuột không dây Logitech M331", 320000, "Logitech", "điện tử"), ("Bàn phím cơ Akko 3068", 1450000, "Akko Store", "điện tử"),
        ("Nồi chiên không dầu Lock&Lock 5.2L", 1590000, "Lock&Lock", "gia dụng"), ("Ấm siêu tốc Sunhouse 1.8L", 259000, "Sunhouse", "gia dụng"),
        ("Bình giữ nhiệt Lock&Lock 500ml", 329000, "Lock&Lock", "gia dụng"), ("Quạt mini để bàn", 149000, "Shop Nhà Xinh", "gia dụng"),
        ("Áo thun cotton nam basic", 159000, "Coolmate", "thời trang"), ("Váy hoa nhí công sở", 389000, "Elise", "thời trang"),
        ("Giày thể thao Biti's Hunter", 899000, "Biti's", "thời trang"), ("Balo laptop chống nước", 450000, "Mikkor", "thời trang"),
        ("Kem chống nắng Anessa 60ml", 465000, "Watsons", "làm đẹp"), ("Sữa rửa mặt Cerave 236ml", 385000, "Guardian", "làm đẹp"),
        ("Bỉm Bobby size M 76 miếng", 349000, "Bobby Official", "mẹ và bé"), ("Sữa bột Meiji 800g", 535000, "Con Cưng", "mẹ và bé"),
        ("Sách Nhà giả kim", 79000, "Tiki Trading", "sách"), ("Sách Đắc nhân tâm", 86000, "Fahasa", "sách"),
        ("Ốp lưng iPhone 15 trong suốt", 89000, "Phụ kiện Hải", "điện tử"), ("Đèn ngủ cảm ứng", 129000, "Shop Nhà Xinh", "gia dụng"),
        ("Thảm tập yoga TPE 6mm", 239000, "Sport1", "thể thao"), ("Bình nước thể thao 1 lít", 99000, "Sport1", "thể thao")]
GROC = [("Trứng gà ta hộp 10 quả", 42000, "hộp", "trứng"), ("Trứng gà công nghiệp vỉ 10 quả", 32000, "vỉ", "trứng"),
        ("Trứng vịt vỉ 10 quả", 38000, "vỉ", "trứng"), ("Sữa tươi Vinamilk không đường 1L", 36000, "hộp", "sữa"),
        ("Sữa tươi TH true milk ít đường 1L", 38000, "hộp", "sữa"), ("Sữa chua Vinamilk lốc 4 hộp", 26000, "lốc", "sữa"),
        ("Gạo ST25 túi 5kg", 185000, "túi", "gạo"), ("Gạo tám thơm túi 5kg", 120000, "túi", "gạo"),
        ("Thịt ba chỉ heo 500g", 85000, "khay", "thịt"), ("Thịt bò thăn 300g", 115000, "khay", "thịt"),
        ("Ức gà phi lê 500g", 62000, "khay", "thịt"), ("Cá hồi phi lê 200g", 135000, "khay", "hải sản"),
        ("Tôm sú 500g", 160000, "khay", "hải sản"), ("Rau muống 500g", 15000, "bó", "rau"), ("Cải ngọt 500g", 18000, "bó", "rau"),
        ("Cà chua 1kg", 32000, "kg", "rau"), ("Khoai tây 1kg", 28000, "kg", "rau"), ("Hành tây 500g", 15000, "túi", "rau"),
        ("Chuối già 1 nải", 30000, "nải", "trái cây"), ("Táo Envy 1kg", 145000, "kg", "trái cây"), ("Cam sành 1kg", 35000, "kg", "trái cây"),
        ("Nước mắm Nam Ngư 750ml", 42000, "chai", "gia vị"), ("Dầu ăn Simply 1L", 58000, "chai", "gia vị"),
        ("Mì Hảo Hảo thùng 30 gói", 115000, "thùng", "đồ khô"), ("Bánh mì sandwich Kinh Đô", 25000, "gói", "bánh"),
        ("Đậu phụ 2 bìa", 12000, "gói", "đồ chay"), ("Nước suối Lavie 500ml lốc 6", 30000, "lốc", "đồ uống")]
PANTRY = [("Trứng gà", "quả", 4, 20), ("Gạo", "kg", 1, 10), ("Sữa tươi", "hộp", 1, 8), ("Mì gói", "gói", 1, 15),
          ("Nước mắm", "chai", 1, 2), ("Dầu ăn", "chai", 1, 2), ("Đường", "kg", 1, 3), ("Bột mì", "kg", 1, 3),
          ("Cà chua", "quả", 2, 8), ("Hành tây", "củ", 1, 6), ("Khoai tây", "củ", 2, 10), ("Thịt ba chỉ", "gram", 200, 1000),
          ("Ức gà", "gram", 200, 800), ("Tỏi", "củ", 2, 10), ("Sữa chua", "hộp", 2, 12), ("Bánh mì sandwich", "lát", 4, 20),
          ("Đậu phụ", "bìa", 1, 4), ("Cà phê bột", "gói", 1, 4), ("Bí đỏ", "gram", 300, 1500), ("Nước suối", "chai", 2, 12)]
RECIPES = [
    ("Trứng chiên cà chua", 2, ["món nhanh", "trứng"], [("Trứng gà", 4, "quả"), ("Cà chua", 2, "quả"), ("Hành lá", 2, "cây")]),
    ("Canh bí đỏ thịt bằm", 4, ["canh", "bí đỏ"], [("Bí đỏ", 500, "gram"), ("Thịt bằm", 200, "gram"), ("Hành tím", 2, "củ")]),
    ("Súp bí đỏ kem", 2, ["súp", "bí đỏ", "ăn sáng"], [("Bí đỏ", 400, "gram"), ("Sữa tươi", 1, "hộp"), ("Hành tây", 1, "củ")]),
    ("Thịt kho trứng", 4, ["kho", "món Tết"], [("Thịt ba chỉ", 600, "gram"), ("Trứng vịt", 6, "quả"), ("Nước dừa", 1, "lít")]),
    ("Gà xào sả ớt", 3, ["gà", "xào"], [("Ức gà", 500, "gram"), ("Sả", 3, "cây"), ("Ớt", 2, "quả")]),
    ("Bò lúc lắc", 2, ["bò", "xào"], [("Thịt bò thăn", 300, "gram"), ("Hành tây", 1, "củ"), ("Ớt chuông", 1, "quả")]),
    ("Cá hồi áp chảo", 2, ["cá", "eat clean"], [("Cá hồi phi lê", 400, "gram"), ("Chanh", 1, "quả"), ("Tỏi", 3, "tép")]),
    ("Bánh pancake chuối", 2, ["bánh", "ăn sáng", "chuối"], [("Bột mì", 200, "gram"), ("Trứng gà", 2, "quả"), ("Chuối", 2, "quả")]),
    ("Canh chua cá lóc", 4, ["canh", "miền Tây"], [("Cá lóc", 600, "gram"), ("Cà chua", 2, "quả"), ("Dứa", 0.5, "quả")]),
    ("Đậu phụ sốt cà chua", 2, ["chay", "đậu phụ"], [("Đậu phụ", 2, "bìa"), ("Cà chua", 3, "quả"), ("Hành lá", 2, "cây")]),
    ("Phở bò", 4, ["phở", "bò", "ăn sáng"], [("Bánh phở", 800, "gram"), ("Thịt bò", 400, "gram"), ("Xương bò", 1, "kg")]),
    ("Salad ức gà", 1, ["salad", "eat clean", "gà"], [("Ức gà", 150, "gram"), ("Xà lách", 100, "gram"), ("Cà chua bi", 6, "quả")]),
    ("Mì xào bò", 2, ["mì", "bò"], [("Mì gói", 2, "gói"), ("Thịt bò", 200, "gram"), ("Cải ngọt", 200, "gram")]),
    ("Sinh tố bơ", 2, ["đồ uống", "bơ"], [("Bơ", 2, "quả"), ("Sữa đặc", 3, "thìa"), ("Đá", 1, "cốc")]),
]
EVENTS = [("Liveshow Hà Anh Tuấn", "ca nhạc"), ("Đêm nhạc Mỹ Tâm", "ca nhạc"), ("Concert Đen Vâu", "ca nhạc"),
          ("Hoà nhạc giao hưởng mùa đông", "ca nhạc"), ("Kịch Tấm Cám", "kịch"), ("Kịch Bỉ vỏ", "kịch"),
          ("Chung kết V.League", "thể thao"), ("Việt Nam gặp Thái Lan", "thể thao"), ("Triển lãm tranh Đông Hồ", "triển lãm"),
          ("Triển lãm ô tô 2026", "triển lãm"), ("Stand-up comedy Saigon Tếu", "hài kịch"), ("Phim Lật mặt 8 suất đặc biệt", "phim"),
          ("Lễ hội ẩm thực đường phố", "lễ hội"), ("Múa rối nước Thăng Long", "nghệ thuật truyền thống"), ("Ballet Hồ thiên nga", "múa")]
VENUES = {"Hà Nội": ["Nhà hát Lớn Hà Nội", "Sân vận động Mỹ Đình", "Cung Văn hoá Hữu nghị", "Trung tâm Hội nghị Quốc gia", "Nhà hát Tuổi trẻ"],
          "TP.HCM": ["Nhà hát Thành phố", "Sân vận động Thống Nhất", "Nhà hát Hoà Bình", "SECC Quận 7", "Nhà văn hoá Thanh Niên"],
          "Đà Nẵng": ["Cung Thể thao Tiên Sơn", "Nhà hát Trưng Vương", "Sân vận động Hoà Xuân", "Công viên Châu Á"],
          "Huế": ["Nhà hát Sông Hương", "Trung tâm Văn hoá Phương Nam", "Sân vận động Tự Do"],
          "Cần Thơ": ["Nhà hát Tây Đô", "Sân vận động Cần Thơ", "Trung tâm Hội nghị Cần Thơ"]}
HABITS = ["Uống đủ 2 lít nước", "Chạy bộ buổi sáng", "Đọc sách 20 phút", "Thiền 10 phút", "Học tiếng Anh", "Ngủ trước 11 giờ",
          "Tập yoga", "Không uống trà sữa", "Đi bộ 8000 bước", "Viết nhật ký", "Tập gym", "Ăn rau mỗi bữa", "Uống vitamin"]
STOCKS = [("VNM", "Vinamilk", 62000), ("FPT", "FPT Corp", 128500), ("HPG", "Hoà Phát", 26800), ("VCB", "Vietcombank", 91200),
          ("MWG", "Thế Giới Di Động", 58300), ("VIC", "Vingroup", 44100), ("TCB", "Techcombank", 24500), ("MSN", "Masan", 73400),
          ("SSI", "Chứng khoán SSI", 33200), ("VHM", "Vinhomes", 41700), ("GAS", "PV Gas", 69800), ("ACB", "ACB", 25300),
          ("MBB", "MB Bank", 23900), ("VJC", "Vietjet", 101500), ("PNJ", "Vàng bạc PNJ", 95600), ("REE", "Cơ điện lạnh REE", 66200)]
DICT = [("cảm ơn", "en", "thank you"), ("xin chào", "en", "hello"), ("bao nhiêu tiền", "en", "how much is it"),
        ("cảm ơn", "ja", "ありがとう"), ("xin chào", "ko", "안녕하세요"), ("nhà vệ sinh ở đâu", "en", "where is the toilet")]


def rid(rng, prefix, used):
    while True:
        i = f"{prefix}_{rng.randrange(100, 9999)}"
        if i not in used:
            used.add(i)
            return i


def iso(d: datetime):
    return d.strftime("%Y-%m-%dT%H:%M:00+07:00")


def gen_app(app, rng, now: datetime, city):
    used = set()
    c = CITY[city]
    if app == "ecommerce":
        prods = []
        for name, price, seller, cat in rng.sample(ECOM, rng.randint(8, 13)):
            prods.append({"id": rid(rng, "prod", used), "name": name, "price": price, "seller": seller, "category": cat,
                          "rating": round(rng.uniform(3.8, 5.0), 1), "in_stock": rng.random() > .12})
        orders = []
        for k in range(rng.randint(2, 5)):
            items = [{"product_id": rid(rng, "prod", used), "name": n, "price": p, "quantity": rng.choice([1, 1, 1, 2])}
                     for n, p, _, _ in rng.sample(ECOM, rng.choice([1, 1, 2]))]
            st = rng.choice(["placed", "shipping", "shipping", "delivered", "delivered", "cancelled"])
            placed = now - timedelta(days=rng.randint(0, 12), hours=rng.randint(0, 10))
            o = {"id": rid(rng, "ord", used), "items": items, "total": sum(x["price"] * x["quantity"] for x in items),
                 "status": st, "placed_at": iso(placed), "payment": rng.choice(["cod", "ewallet", "bank"])}
            if st == "delivered":
                o["delivered_at"] = iso(placed + timedelta(days=rng.randint(1, 3)))
            orders.append(o)
        return {"products": prods, "cart": [], "orders": orders, "returns": []}
    if app == "grocery":
        prods = [{"id": rid(rng, "gp", used), "name": n, "price": p, "unit": u, "category": cat, "in_stock": rng.random() > .1}
                 for n, p, u, cat in rng.sample(GROC, rng.randint(12, 18))]
        return {"products": prods, "cart": [], "orders": []}
    if app == "pantry":
        return {"items": [{"id": rid(rng, "pan", used), "name": n, "stock": rng.choice([0, lo, lo * 2, rng.randint(lo, hi)]) if lo > 1
                           else rng.randint(0, hi), "unit": u} for n, u, lo, hi in rng.sample(PANTRY, rng.randint(7, 12))]}
    if app == "recipes":
        out = []
        for n, sv, tags, ings in rng.sample(RECIPES, rng.randint(5, 9)):
            out.append({"id": rid(rng, "rcp", used), "name": n, "servings": sv, "tags": tags, "time_min": rng.choice([15, 20, 30, 45, 60]),
                        "ingredients": [{"name": a, "quantity": q, "unit": u} for a, q, u in ings],
                        "steps": ["Sơ chế nguyên liệu", "Nấu chín", "Nêm nếm vừa ăn và bày ra đĩa"]})
        saved = [{"id": rid(rng, "sav", used), "recipe_id": out[0]["id"]}] if rng.random() < .4 else []
        return {"recipes": out, "saved": saved}
    if app == "event_tickets":
        ev = []
        for n, cat in rng.sample(EVENTS, rng.randint(5, 8)):
            d = now + timedelta(days=rng.randint(1, 20))
            ev.append({"id": rid(rng, "ev", used), "name": n, "category": cat, "date": d.strftime("%Y-%m-%d"),
                       "time": rng.choice(["19:00", "19:30", "20:00", "15:00", "09:00"]), "venue": rng.choice(VENUES[city]),
                       "price": rng.choice([150000, 200000, 300000, 450000, 500000, 800000, 1200000]),
                       "available": rng.choice([0, 2, 3, 5, 12, 40, 100])})
        return {"events": ev, "bookings": []}
    if app == "habit_tracker":
        hs = []
        for n in rng.sample(HABITS, rng.randint(3, 6)):
            lag = rng.choice([0, 1, 1, 1, 2, 3])
            hs.append({"id": rid(rng, "hab", used), "name": n, "streak": 0 if lag > 1 and rng.random() < .3 else rng.randint(1, 30),
                       "last_logged": (now - timedelta(days=lag)).strftime("%Y-%m-%d")})
        return {"habits": hs, "logs": []}
    if app == "parking":
        lots = [{"id": rid(rng, "lot", used), "name": n, "address": f"{a}, {area}, {city}", "area": area,
                 "price_per_hour": rng.choice([10000, 15000, 20000, 25000, 30000, 40000]), "available_spots": rng.choice([0, 3, 8, 15, 30, 52])}
                for n, a, area in rng.sample(c["lots"], min(len(c["lots"]), rng.randint(3, 6)))]
        sessions = []
        if rng.random() < .5:
            lot = rng.choice(lots)
            st = now - timedelta(hours=rng.randint(1, 3))
            h = rng.randint(2, 4)
            sessions.append({"id": rid(rng, "park", used), "lot_id": lot["id"], "from_time": iso(st), "hours": h,
                             "end_time": iso(st + timedelta(hours=h)), "total": lot["price_per_hour"] * h, "status": "active"})
        return {"lots": lots, "sessions": sessions}
    if app == "public_transit":
        routes, deps = [], []
        for num, typ, stops in rng.sample(c["routes"], min(len(c["routes"]), rng.randint(3, 5))):
            r = {"id": rid(rng, "rt", used), "name": num if typ == "metro" else f"Tuyến {num}", "type": typ, "stops": stops,
                 "fare": 7000 if typ == "bus" else rng.choice([8000, 12000, 15000]), "duration_min": 8 * len(stops),
                 "headway_min": rng.choice([10, 15, 20])}
            routes.append(r)
            for s in rng.sample(stops, min(2, len(stops))):
                t0 = now + timedelta(minutes=rng.randint(2, 12))
                for k in range(3):
                    deps.append({"stop": s, "route": r["id"], "time": (t0 + timedelta(minutes=k * r["headway_min"])).strftime("%H:%M")})
        return {"card_balance": rng.choice([0, 12000, 25000, 48000, 90000, 150000]), "routes": routes, "departures": deps, "topups": []}
    if app == "stocks":
        pick = rng.sample(STOCKS, rng.randint(7, 11))
        hold = [{"symbol": s, "name": n, "quantity": rng.choice([100, 200, 500, 1000, 300]), "avg_price": int(p * rng.uniform(.8, 1.15)) // 100 * 100,
                 "price": p} for s, n, p in pick[:rng.randint(2, 5)]]
        quotes = [{"symbol": s, "name": n, "price": p, "change_pct": round(rng.uniform(-4, 4), 2)} for s, n, p in pick]
        quotes.append({"symbol": "VNINDEX", "name": "Chỉ số VN-Index", "price": rng.randint(1250, 1350), "change_pct": round(rng.uniform(-2, 2), 2)})
        return {"holdings": hold, "orders": [], "alerts": [], "quotes": quotes}
    if app == "train_bus_tickets":
        trips = []
        dests = rng.sample(TRAVEL[city], min(3, len(TRAVEL[city])))
        for dst in dests:
            for day in rng.sample(range(1, 10), 2):
                d = (now + timedelta(days=day)).strftime("%Y-%m-%d")
                for typ in rng.sample(["bus", "train"], rng.randint(1, 2)):
                    for _ in range(rng.randint(1, 2)):
                        h = rng.choice([5, 6, 7, 8, 9, 13, 14, 19, 21, 22])
                        dur = rng.randint(2, 10)
                        orig, dst2 = (city, dst) if rng.random() < .75 else (dst, city)
                        trips.append({"id": rid(rng, "trip", used), "type": typ,
                                      "operator": rng.choice(BUS_OPS if typ == "bus" else TRAIN_OPS),
                                      "origin": orig, "destination": dst2, "date": d, "depart": f"{h:02d}:{rng.choice(['00', '15', '30', '45'])}",
                                      "arrive": f"{(h + dur) % 24:02d}:{rng.choice(['00', '20', '40'])}",
                                      "price": rng.choice([180000, 220000, 250000, 320000, 450000, 650000, 890000]),
                                      "seats_left": rng.choice([0, 1, 2, 4, 9, 20, 35])})
        trips = [t for t in trips if t["seats_left"] or rng.random() < .3]
        bookings = []
        if rng.random() < .5 and trips:
            t = rng.choice(trips)
            bookings.append({"id": rid(rng, "tk", used), "trip_id": t["id"], "seats": 1, "total": t["price"], "status": "confirmed"})
        return {"trips": trips, "bookings": bookings}
    if app == "translator":
        return {"dictionary": [{"text": a, "to_lang": l, "translation": t} for a, l, t in rng.sample(DICT, rng.randint(0, 3))]}
    raise ValueError(app)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1400)
    ap.add_argument("--seed", default="c4")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    cat = json.load(open(HERE / "root" / "public_test" / "public_test_tools_catalog.json", encoding="utf-8"))
    tools = {x["id"]: [t["name"] for t in x["tools"]] for x in cat["apps"]}
    seen_ok = set(tools) - set(NEW) - {"sys"} - UNSEEN
    rows = [json.loads(x) for x in open(REPO / "baseline" / "splits" / "train_sft.jsonl", encoding="utf-8")]
    ENV_OUT.mkdir(parents=True, exist_ok=True)
    with open(HERE / "envs.jsonl", "w", encoding="utf-8") as f:
        for i in range(a.n):
            focus = NEW[i % len(NEW)]
            b = rng.choice(rows)
            st = json.load(open(DATA / "train" / "train_environment" / b["id"] / "state.json", encoding="utf-8"))
            have = [x for x in b["context"]["installed_apps"] if x in seen_ok and x in st]
            aff = [x for x in AFFINITY[focus] if x in have]
            rest = [x for x in have if x not in aff]
            seen = aff[:rng.randint(2, 4)] + rng.sample(rest, min(len(rest), rng.randint(1, 3)))
            new = [focus]
            if rng.random() < .4 and focus in NEW_PAIR:
                new.append(rng.choice(NEW_PAIR[focus]))
            if rng.random() < .3:
                new.append(rng.choice([x for x in NEW if x not in new]))
            now = datetime.fromisoformat(b["context"]["current_time"]).replace(tzinfo=None)
            city = b["context"]["user_profile"].get("city")
            apps = rng.sample(seen + new, len(seen + new))
            sid = f"public_c4_{i + 1:04d}"
            state = {x: (st[x] if x in st and x not in NEW else gen_app(x, rng, now, city)) for x in apps}
            state["_meta"] = {"question_id": sid, "current_time": b["context"]["current_time"],
                              "tools": sorted(t for x in apps for t in tools[x])}
            d = ENV_OUT / sid
            d.mkdir(exist_ok=True)
            json.dump(state, open(d / "state.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            ctx = {**{k: v for k, v in b["context"].items() if k != "installed_apps"},
                   "installed_apps": {x: {"tools": tools[x]} for x in apps}}
            f.write(json.dumps({"id": sid, "context": ctx, "focus": focus, "new_apps": new, "base_id": b["id"]},
                               ensure_ascii=False) + "\n")
    print(a.n, "env ->", ENV_OUT)


if __name__ == "__main__":
    main()
