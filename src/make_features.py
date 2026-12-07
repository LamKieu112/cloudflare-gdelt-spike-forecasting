import pandas as pd, numpy as np

LABELS = "cloudflare_l7_spike_labels_k4_m1_eval.csv"
GDELT = "GDELT_2_0.csv"
OUT = "model_table_news_features.csv"
MAP = {"DE": "DEU", "IL": "ISR", "UA": "UKR"}

g = pd.read_csv(GDELT, parse_dates=["arrival_date"])
g["protest_share"] = g["protest_count"] / g["total_events"]
days = pd.date_range(g.arrival_date.min(), g.arrival_date.max())

def wide(grp, cols):
    d = g[g.target_group == grp].set_index("arrival_date")[cols].reindex(days)  # missing days stay NaN
    return d

def lag_mean(s, a, b, min_n):
    """Mean of days t-a .. t-b (a<b). NaN if fewer than min_n valid days."""
    parts = [s.shift(k) for k in range(a, b + 1)]
    m = pd.concat(parts, axis=1)
    out = m.mean(axis=1)
    out[m.notna().sum(axis=1) < min_n] = np.nan
    return out

feat = {}
for c, grp in MAP.items():
    d = wide(grp, ["conflict_share", "protest_share", "avg_tone", "avg_goldstein"])
    f = pd.DataFrame(index=days)
    f["conflict_share"] = d.conflict_share
    f["protest_share"] = d.protest_share
    f["avg_tone"] = d.avg_tone
    f["avg_goldstein"] = d.avg_goldstein
    for v in ["conflict_share", "protest_share", "avg_tone"]:
        f[f"{v}_l1_3"] = lag_mean(d[v], 1, 3, 2)
        f[f"{v}_l4_7"] = lag_mean(d[v], 4, 7, 3)
    for reg in ["REG_EEU", "REG_MEA"]:
        r = wide(reg, ["conflict_share"])["conflict_share"]
        tag = reg.lower()
        f[f"{tag}_conflict_share"] = r
        f[f"{tag}_conflict_share_l1_3"] = lag_mean(r, 1, 3, 2)
    f["country"] = c
    feat[c] = f.reset_index().rename(columns={"index": "date"})
F = pd.concat(feat.values(), ignore_index=True)

L = pd.read_csv(LABELS, parse_dates=["date"])
keep = ["date", "country", "in_eval", "level", "spike", "y_h1", "y_h3", "target_share_pct", "baseline", "ratio"]
M = L[keep].merge(F, on=["date", "country"], how="left")
feat_cols = [c for c in F.columns if c not in ("date", "country")]
M["news_complete"] = M[feat_cols].notna().all(axis=1)
M.to_csv(OUT, index=False)

print("feature columns:", len(feat_cols)); print(feat_cols)
ev = M[M.in_eval]
print("in_eval rows:", len(ev), "| with all news features:", int(ev.news_complete.sum()))
print("in_eval rows missing news features, by country:", ev[~ev.news_complete].groupby("country").size().to_dict())
bad = ev[~ev.news_complete].date
print("dates affected:", bad.min().date(), "to", bad.max().date(), "| n days:", bad.nunique())
for h in ["y_h1", "y_h3"]:
    u = ev[ev.news_complete & ev[h].notna()]
    print(h, "usable rows:", u.groupby("country").size().to_dict(), "| positives:", u.groupby("country")[h].sum().astype(int).to_dict())
lost = ev[~ev.news_complete & (ev.level == "High")]
print("High days lost to missing news:", lost.groupby("country").size().to_dict())
