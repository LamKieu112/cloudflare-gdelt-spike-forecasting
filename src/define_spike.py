import numpy as np
import pandas as pd

IN_CSV = "cloudflare_l7_target_share_daily_clean.csv"
# Tham số (chọn trên giai đoạn train, không chỉnh theo kết quả mô hình)
N_WEEKS = 8        # cửa sổ quá khứ: 8 tuần, chỉ lấy cùng thứ trong tuần
MIN_WEEKS = 4      # cần tối thiểu 4 quan sát hợp lệ mới tính baseline
RATIO_K = 4.0      # spike nếu giá trị >= RATIO_K x baseline
MIN_ABS_PP = 1.0   # và vượt baseline ít nhất 1.0 điểm % (tránh baseline ~0)

OUT_CSV = f"cloudflare_l7_spike_labels_k{RATIO_K:g}_m{MIN_ABS_PP:g}.csv"
HORIZONS = [1, 3]  # dự báo trước 1 và 3 ngày

df = pd.read_csv(IN_CSV, parse_dates=["date"]).sort_values(["country", "date"])
out = []

for c, g in df.groupby("country"):
    g = g.set_index("date").asfreq("D")  # đảm bảo đủ ngày liên tục
    g["country"] = c
    x = g["target_share_pct"]

    # Baseline theo cùng thứ trong tuần: trung vị của N_WEEKS tuần trước đó.
    # shift(1) trong từng nhóm thứ -> chỉ dùng dữ liệu TRƯỚC ngày t (không rò rỉ).
    dow = g.index.day_of_week
    base = (
        x.groupby(dow)
        .transform(lambda s: s.shift(1).rolling(N_WEEKS, min_periods=MIN_WEEKS).median())
    )
    g["baseline"] = base
    g["ratio"] = x / base.replace(0, np.nan)

    spike = (x >= RATIO_K * base) & ((x - base) >= MIN_ABS_PP)
    g["spike"] = spike.astype("float")
    g.loc[x.isna() | base.isna(), "spike"] = np.nan  # ngày thiếu -> NaN, không gán 0

    # Nhãn dự báo: spike tại t+h, đặc trưng dùng thông tin đến hết ngày t
    for h in HORIZONS:
        g[f"y_h{h}"] = g["spike"].shift(-h)

    out.append(g.reset_index())

res = pd.concat(out, ignore_index=True)
res.to_csv(OUT_CSV, index=False)

print("Tỷ lệ spike theo nước (bỏ NaN):")
print(res.groupby("country")["spike"].agg(["mean", "sum", "count"]))
print("\nSố ngày NaN theo nước:")
print(res.groupby("country")["spike"].apply(lambda s: s.isna().sum()))