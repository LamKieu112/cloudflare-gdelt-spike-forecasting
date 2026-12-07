"""M1 / M2: does adding GDELT news features improve on the traffic-only model M0?

M0 : regularised logistic regression, traffic features only
M1 : same model plus 14 GDELT features
M2 : gradient-boosted trees on traffic + news features (fixed settings, no tuning)
All models are fitted and scored on the SAME rows (rows with complete news features).
Folds, purging, and metrics follow m0_baseline.py.
"""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score

src = open("m0_baseline.py").read().split("res, coefs = [], []")[0]
exec(src)                      # loads M, D, FEATS, NUM, BIN, FOLDS, C_GRID, helpers (rows, ap, ...)

NEWS = ["conflict_share", "protest_share", "avg_tone", "avg_goldstein",
        "conflict_share_l1_3", "conflict_share_l4_7", "protest_share_l1_3", "protest_share_l4_7",
        "avg_tone_l1_3", "avg_tone_l4_7", "reg_eeu_conflict_share", "reg_eeu_conflict_share_l1_3",
        "reg_mea_conflict_share", "reg_mea_conflict_share_l1_3"]
N = M[["date", "country"] + NEWS]
D = D.merge(N, on=["date", "country"], how="left")

def rows2(h, start, end):
    m = (D.date >= start) & (D.date <= end) & D.in_eval & D[FEATS + NEWS + [f"y{h}"]].notna().all(axis=1)
    return D[m].copy()

def design(tr, te, cols_num, cols_bin):
    sc = StandardScaler().fit(tr[cols_num])
    f = lambda d: np.hstack([sc.transform(d[cols_num]), d[cols_bin].values])
    return f(tr), f(te)

def fit_lr(tr, te, h, C, num, binc):
    a, b = design(tr, te, num, binc)
    clf = LogisticRegression(C=C, max_iter=3000).fit(a, tr[f"y{h}"])
    return clf.predict_proba(b)[:, 1], clf

def choose_C2(h, tr_end, va_s, va_e, num, binc):
    tr, va = rows2(h, "2021-01-01", tr_end), rows2(h, va_s, va_e)
    best, bap = C_GRID[0], -1
    for C in C_GRID:
        p, _ = fit_lr(tr, va, h, C, num, binc)
        a = average_precision_score(va[f"y{h}"], p)
        if a > bap + 1e-9: best, bap = C, a
    return best

B0N, B0B = NUM, BIN + ["is_IL", "is_UA"]
B1N, B1B = NUM + NEWS, BIN + ["is_IL", "is_UA"]
rng = np.random.default_rng(7)

def boot(te, y, nrep=1000, block=14):
    dates = np.sort(te.date.unique()); n = len(dates); by = {k: v.index.values for k, v in te.groupby("date")}
    nb = int(np.ceil(n / block)); out = {k: [] for k in ["M0", "M1", "M2", "d10", "d20"]}
    for _ in range(nrep):
        st = rng.integers(0, max(n - block, 1), nb)
        ds = np.concatenate([dates[s:s + block] for s in st])[:n]
        sub = te.loc[np.concatenate([by[d] for d in ds])]
        if sub[y].sum() == 0: continue
        a = {k: ap(sub[y], sub[k]) for k in ["M0", "M1", "M2"]}
        for k in a: out[k].append(a[k])
        out["d10"].append(a["M1"] - a["M0"]); out["d20"].append(a["M2"] - a["M0"])
    return {k: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) for k, v in out.items() if len(v) > 50}

res, coefs = [], []
for h in HORIZONS:
    y = f"y{h}"
    for fold, (tr_end, ts, te_end) in FOLDS.items():
        tre = (pd.Timestamp(tr_end) - pd.Timedelta(days=h)).strftime("%Y-%m-%d")
        if fold == "A": args = ("2022-08-31", "2022-09-01", tre)
        else: args = ("2022-12-28", "2023-01-01", (pd.Timestamp("2023-12-31") - pd.Timedelta(days=h)).strftime("%Y-%m-%d"))
        C0, C1 = choose_C2(h, *args, B0N, B0B), choose_C2(h, *args, B1N, B1B)
        tr, te = rows2(h, "2021-01-01", tre), rows2(h, ts, te_end)
        p0, _ = fit_lr(tr, te, h, C0, B0N, B0B)
        p1, clf1 = fit_lr(tr, te, h, C1, B1N, B1B)
        gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, l2_regularization=1.0,
                                            min_samples_leaf=20, random_state=0)
        gb.fit(tr[FEATS + NEWS], tr[y]); p2 = gb.predict_proba(te[FEATS + NEWS])[:, 1]
        te = te.assign(M0=p0, M1=p1, M2=p2, ladder=2 * te.high_today + te.medium_today)
        coefs.append(pd.Series(dict(zip(B1N + B1B, clf1.coef_[0])), name=f"h{h}_fold{fold}_C{C1}"))
        for grp in ["DE", "IL", "UA", "ALL"]:
            sub = te if grp == "ALL" else te[te.country == grp]
            for subset in ["all", "onset"]:
                s = sub if subset == "all" else sub[sub.high_today == 0]
                s = s.reset_index(drop=True)
                row = dict(horizon=h, fold=fold, group=grp, subset=subset, C0=C0, C1=C1, n=len(s),
                           positives=int(s[y].sum()), prevalence=s[y].mean())
                for k in ["ladder", "M0", "M1", "M2"]: row[f"AP_{k}"] = ap(s[y], s[k])
                if s[y].sum() >= 3:
                    ci = boot(s, y)
                    for k, name in [("d10", "M1_minus_M0"), ("d20", "M2_minus_M0")]:
                        if k in ci: row[name + "_lo"], row[name + "_hi"] = ci[k]
                row["M1_minus_M0"] = row["AP_M1"] - row["AP_M0"]; row["M2_minus_M0"] = row["AP_M2"] - row["AP_M0"]
                res.append(row)
R = pd.DataFrame(res)
R.insert(2, "test_year", R["fold"].map({"A": "2023", "B": "2024-2025"}))
R.to_csv("results_M1.csv", index=False)

pd.DataFrame(coefs).round(3).to_csv("coefficients_M1.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
cols = ["horizon", "fold", "test_year", "group", "subset", "n", "positives", "prevalence", "AP_ladder", "AP_M0", "AP_M1", "AP_M2",
        "M1_minus_M0", "M1_minus_M0_lo", "M1_minus_M0_hi", "M2_minus_M0", "M2_minus_M0_lo", "M2_minus_M0_hi"]
print(R[R.group == "ALL"][cols].round(3).to_string(index=False))
print(); print(R[(R.group != "ALL") & (R.subset == "all")][cols].round(3).to_string(index=False))

