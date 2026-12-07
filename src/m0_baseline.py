"""M0: traffic-only baselines for forecasting High days 1 and 3 days ahead.

Models
  persistence : score = 1 if today is High
  ladder      : score = 2 if High, 1 if Medium, 0 if Low (the Medium-day warning)
  M0          : L2-regularised logistic regression on traffic features only
Folds (expanding window, training rows purged so their label dates do not enter the test period)
  A: train to 2022-12-31, test 2023
  B: train to 2023-12-31, test 2024-2025
"""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, brier_score_loss

SRC = "model_table_news_features.csv"
HORIZONS = [1, 3]
FOLDS = {"A": ("2022-12-31", "2023-01-01", "2023-12-31"),
         "B": ("2023-12-31", "2024-01-01", "2025-12-31")}
C_GRID = [0.01, 0.1, 1, 10]
NUM = ["log_ratio", "log_ratio_l1", "log_ratio_l2", "log_ratio_max7",
       "n_high_7d", "n_medhigh_7d", "days_since_high"]
BIN = ["high_today", "medium_today"]
rng = np.random.default_rng(42)

M = pd.read_csv(SRC, parse_dates=["date"])

def build(g):
    d = g.sort_values("date").set_index("date").asfreq("D")
    high = d["spike"]
    med = ((d["spike"] == 0) & (d["ratio"] >= 2)).astype(float).where(d["spike"].notna())
    lr = np.log(d["ratio"].clip(0.1, 50))
    f = pd.DataFrame(index=d.index)
    f["high_today"], f["medium_today"], f["log_ratio"] = high, med, lr
    f["log_ratio_l1"], f["log_ratio_l2"] = lr.shift(1), lr.shift(2)
    f["log_ratio_max7"] = lr.rolling(7, min_periods=5).max()
    f["n_high_7d"] = high.rolling(7, min_periods=5).sum()
    f["n_medhigh_7d"] = (high + med).rolling(7, min_periods=5).sum()
    last, dsh = None, []
    for i, v in enumerate(high.values):
        if v == 1: last = i
        dsh.append(np.nan if np.isnan(v) else (30 if last is None else min(i - last, 30)))
    f["days_since_high"] = dsh
    for h in HORIZONS:
        f[f"y{h}"] = high.shift(-h)
    f["in_eval"] = d["in_eval"].fillna(False).astype(bool)
    f["country"] = g["country"].iloc[0]
    return f.reset_index()

D = pd.concat([build(g) for _, g in M.groupby("country")], ignore_index=True)
D["is_IL"] = (D.country == "IL").astype(float); D["is_UA"] = (D.country == "UA").astype(float)
FEATS = NUM + BIN + ["is_IL", "is_UA"]

def rows(h, start, end):
    m = (D.date >= start) & (D.date <= end) & D.in_eval & D[FEATS + [f"y{h}"]].notna().all(axis=1)
    return D[m].copy()

def fit_predict(tr, te, h, C):
    sc = StandardScaler().fit(tr[NUM])
    def X(df):
        return np.hstack([sc.transform(df[NUM]), df[BIN + ["is_IL", "is_UA"]].values])
    clf = LogisticRegression(C=C, max_iter=2000).fit(X(tr), tr[f"y{h}"])
    return clf.predict_proba(X(te))[:, 1], clf

def choose_C(h, tr_end, va_start, va_end):
    tr, va = rows(h, "2021-01-01", tr_end), rows(h, va_start, va_end)
    best, bestap = C_GRID[0], -1
    for C in C_GRID:
        p, _ = fit_predict(tr, va, h, C)
        ap = average_precision_score(va[f"y{h}"], p)
        if ap > bestap + 1e-9: best, bestap = C, ap
    return best

def ap(y, s):
    return average_precision_score(y, s) if y.sum() > 0 else np.nan

def block_boot(te, score_cols, y, nrep=1000, block=14):
    dates = np.sort(te.date.unique()); n = len(dates)
    by_date = {k: v.index.values for k, v in te.groupby("date")}
    out = {c: [] for c in score_cols}; out["diff"] = []
    nb = int(np.ceil(n / block))
    for _ in range(nrep):
        starts = rng.integers(0, max(n - block, 1), nb)
        ds = np.concatenate([dates[s:s + block] for s in starts])[:n]
        idx = np.concatenate([by_date[d] for d in ds])
        sub = te.loc[idx]
        if sub[y].sum() == 0: continue
        a = {c: ap(sub[y], sub[c]) for c in score_cols}
        for c in score_cols: out[c].append(a[c])
        out["diff"].append(a["M0"] - a["ladder"])
    return {k: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) for k, v in out.items() if len(v) > 50}

res, coefs = [], []
for h in HORIZONS:
    y = f"y{h}"
    for fold, (tr_end, te_start, te_end) in FOLDS.items():
        tr_end_h = (pd.Timestamp(tr_end) - pd.Timedelta(days=h)).strftime("%Y-%m-%d")
        if fold == "A":
            C = choose_C(h, "2022-08-31", "2022-09-01", (pd.Timestamp(tr_end) - pd.Timedelta(days=h)).strftime("%Y-%m-%d"))
        else:
            C = choose_C(h, "2022-12-28", "2023-01-01", (pd.Timestamp("2023-12-31") - pd.Timedelta(days=h)).strftime("%Y-%m-%d"))
        tr, te = rows(h, "2021-01-01", tr_end_h), rows(h, te_start, te_end)
        p, clf = fit_predict(tr, te, h, C)
        te = te.assign(M0=p, persistence=te.high_today, ladder=2 * te.high_today + te.medium_today)
        coefs.append(pd.Series(dict(zip(NUM + BIN + ["is_IL", "is_UA"],
                                        np.r_[clf.coef_[0]])), name=f"h{h}_fold{fold}_C{C}"))
        base_rate = tr[y].mean()
        for grp in ["DE", "IL", "UA", "ALL"]:
            sub = te if grp == "ALL" else te[te.country == grp]
            for subset in ["all", "onset"]:
                s = sub if subset == "all" else sub[sub.high_today == 0]
                if len(s) == 0: continue
                row = dict(horizon=h, fold=fold, group=grp, subset=subset, C=C, n=len(s),
                           positives=int(s[y].sum()), prevalence=s[y].mean())
                for c in ["persistence", "ladder", "M0"]:
                    row[f"AP_{c}"] = ap(s[y], s[c])
                if s[y].sum() >= 3:
                    ci = block_boot(s.reset_index(drop=True), ["ladder", "M0"], y)
                    if "M0" in ci: row["AP_M0_lo"], row["AP_M0_hi"] = ci["M0"]
                    if "diff" in ci: row["diff_lo"], row["diff_hi"] = ci["diff"]
                row["brier_skill_M0"] = 1 - brier_score_loss(s[y], s["M0"]) / brier_score_loss(s[y], np.full(len(s), base_rate))
                res.append(row)
R = pd.DataFrame(res)
R.to_csv("results_M0.csv", index=False)
pd.DataFrame(coefs).round(3).to_csv("coefficients_M0.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
cols = ["horizon", "fold", "group", "subset", "n", "positives", "prevalence", "AP_persistence", "AP_ladder", "AP_M0", "AP_M0_lo", "AP_M0_hi", "diff_lo", "diff_hi", "brier_skill_M0"]
print(R[cols].round(3).to_string(index=False))
print(pd.DataFrame(coefs).round(2).T.to_string())
