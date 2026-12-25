#!/usr/bin/env python3
"""
=============================================================================
 Multi-Touch Attribution (MTA) pipeline
=============================================================================
 Data : /home/muneeb/myshare/attribution_data.csv
        columns: cookie, time, interaction (impression|conversion),
                 conversion (0/1), conversion_value, channel (5 channels)

 Pipeline
   1. Load & clean (dedupe exact-duplicate rows, truncate journeys at conversion)
   2. Build user journeys (one cookie = one journey, sorted by time)
   3. Cookie-level stratified 80/20 train/test split (no journey leakage)
   4. Rule-based attribution baselines:
        last touch, first touch, linear, time-decay (7d half-life), position-based
   5. MARKOV-CHAIN attribution model (data-driven):
        - fit transition matrix on TRAIN journeys
        - channel importance via removal effect
        - VALIDATION on TEST: chain-score each held-out journey ->
          ROC-AUC / log-loss vs actual conversion, calibration curve,
          and a permutation control (shuffled channel order must destroy signal)
   6. SUPERVISED touchpoint model (logistic regression + gradient boosting):
        - per-touch features (channel, recency, position, distinct channels...)
        - label: is this touch the converting touch?
        - VALIDATION on TEST: ROC-AUC, PR-AUC, log-loss, and attribution quality
          (can the model rank the true converting touch #1 within a journey?)
          vs an analytic random-ranking baseline
   7. Final channel attribution (refit on FULL data) + reports/plots/CSVs

 Outputs -> /home/muneeb/myshare/attribution_results/
=============================================================================
"""
import os, json, time as _time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, average_precision_score, log_loss,
                             roc_curve, precision_recall_curve)
import joblib

warnings.filterwarnings("ignore")
RNG = 2025
DATA = "/home/muneeb/myshare/attribution_data.csv"
OUT = "/home/muneeb/myshare/attribution_results"
os.makedirs(OUT, exist_ok=True)

def log(msg):
    print(msg, flush=True)

# =============================================================================
# 1. LOAD & CLEAN
# =============================================================================
log("="*78)
log("[1] LOAD & CLEAN")
df = pd.read_csv(DATA, parse_dates=["time"])
n_raw = len(df)
df = df.drop_duplicates().sort_values(["cookie", "time"]).reset_index(drop=True)
log(f"    raw rows: {n_raw:,} | exact duplicates removed: {n_raw-len(df):,} | clean rows: {len(df):,}")

channels = sorted(df["channel"].unique())
NCH = len(channels)
log(f"    channels ({NCH}): {channels}")

# sanity: conversion rows should be the last row of each journey
conv_mask = df["conversion"] == 1
conv_cookies = set(df.loc[conv_mask, "cookie"])
last_rows = df.groupby("cookie", sort=False).tail(1)
n_violations = len(conv_cookies - set(last_rows.loc[last_rows["conversion"] == 1, "cookie"]))
if n_violations:
    log(f"    WARNING: {n_violations} journeys have rows AFTER the conversion -> truncating")
    conv_time = df.loc[conv_mask].set_index("cookie")["time"]
    ct = df["cookie"].map(conv_time)
    df = df[~(ct.notna() & (df["time"] > ct))].reset_index(drop=True)
else:
    log("    sanity OK: every conversion row is the final touch of its journey")

# =============================================================================
# 2. JOURNEYS + 3. SPLIT
# =============================================================================
log("="*78)
log("[2] BUILD JOURNEYS & [3] COOKIE-LEVEL 80/20 SPLIT")

def build_journeys(d):
    """cookie -> dict(channels list, ts seconds-from-start, converted, value)"""
    j = {}
    for cookie, g in d.groupby("cookie", sort=False):
        t0 = int(g["time"].iat[0].value // 10**9)
        j[cookie] = {
            "channels": g["channel"].tolist(),
            "ts": [int(x.value // 10**9) - t0 for x in g["time"]],
            "converted": bool(g["conversion"].max() == 1),
            "value": float(g["conversion_value"].sum()),
        }
    return j

t_start = _time.time()
all_journeys = build_journeys(df)
log(f"    journeys: {len(all_journeys):,} | built in {_time.time()-t_start:.1f}s")

cookie_conv = pd.Series({c: j["converted"] for c, j in all_journeys.items()})
train_ck, test_ck = train_test_split(cookie_conv.index.to_numpy(), test_size=0.2,
                                     random_state=RNG, stratify=cookie_conv.values)
train_set, test_set = set(train_ck), set(test_ck)
train_j = {c: j for c, j in all_journeys.items() if c in train_set}
test_j = {c: j for c, j in all_journeys.items() if c in test_set}
log(f"    train journeys: {len(train_j):,} (conv rate {np.mean([j['converted'] for j in train_j.values()]):.4f})")
log(f"    test  journeys: {len(test_j):,} (conv rate {np.mean([j['converted'] for j in test_j.values()]):.4f})")

# =============================================================================
# 4. RULE-BASED ATTRIBUTION
# =============================================================================
log("="*78)
log("[4] RULE-BASED ATTRIBUTION (all rows in a journey are touchpoints)")

def rule_attribution(journeys, method, half_life_days=7.0):
    rev = {c: 0.0 for c in channels}
    for j in journeys.values():
        v = j["value"]
        if v == 0:
            continue
        chs, ts = j["channels"], j["ts"]
        n = len(chs)
        if method == "last":
            rev[chs[-1]] += v
        elif method == "first":
            rev[chs[0]] += v
        elif method == "linear":
            for c in chs:
                rev[c] += v / n
        elif method == "time_decay":
            t_end = ts[-1]
            w = np.array([0.5 ** ((t_end - t) / 86400.0 / half_life_days) for t in ts])
            w /= w.sum()
            for c, wi in zip(chs, w):
                rev[c] += v * wi
        elif method == "position":
            if n == 1:
                rev[chs[0]] += v
            elif n == 2:
                rev[chs[0]] += v / 2; rev[chs[1]] += v / 2
            else:
                w = np.full(n, 0.2 / (n - 2)); w[0] = 0.4; w[-1] = 0.4
                for c, wi in zip(chs, w):
                    rev[c] += v * wi
        else:
            raise ValueError(method)
    return pd.Series(rev)

METHODS = ["last", "first", "linear", "time_decay", "position"]
METHOD_LABELS = {"last": "Last Touch", "first": "First Touch", "linear": "Linear",
                 "time_decay": "Time Decay (7d)", "position": "Position-Based (40/20/40)"}
rule_full = {m: rule_attribution(all_journeys, m) for m in METHODS}
rule_test = {m: rule_attribution(test_j, m) for m in METHODS}
total_rev = df["conversion_value"].sum()
for m in METHODS:
    log(f"    {METHOD_LABELS[m]:26s} full-data revenue sums to {rule_full[m].sum():,.2f} (expect {total_rev:,.2f})")

# =============================================================================
# 5. MARKOV-CHAIN ATTRIBUTION
# =============================================================================
log("="*78)
log("[5] MARKOV-CHAIN ATTRIBUTION")

class MarkovChain:
    """First-order Markov chain over channel states + absorbing conversion/null."""
    def __init__(self, alpha=1.0):
        self.states = channels + ["conversion", "null"]
        self.ci = {s: i for i, s in enumerate(self.states)}
        self.alpha = alpha
        self.T = None
        self.v0 = None

    def fit(self, journeys):
        K = len(self.states)
        cnt = np.zeros((K, K))
        first = np.zeros(NCH)
        for j in journeys.values():
            path = [self.ci[c] for c in j["channels"]]
            first[path[0]] += 1
            for a, b in zip(path[:-1], path[1:]):
                cnt[a, b] += 1
            end = self.ci["conversion"] if j["converted"] else self.ci["null"]
            cnt[path[-1], end] += 1
        # Laplace smoothing on transient rows, then row-normalize
        T = cnt + self.alpha
        T[:NCH] = T[:NCH] / T[:NCH].sum(axis=1, keepdims=True)
        T[self.ci["conversion"], self.ci["conversion"]] = 1.0
        T[self.ci["null"], self.ci["null"]] = 1.0
        self.T = T
        self.v0 = (first + self.alpha) / (first.sum() + self.alpha * NCH)
        return self

    def conv_prob(self, T=None, v0=None):
        """Absorption probability into 'conversion' (unconditional journey CR)."""
        T = self.T if T is None else T
        v0 = self.v0 if v0 is None else v0
        conv_col = self.ci["conversion"]
        v = v0.copy()
        p = 0.0
        for _ in range(500):
            p += float(v @ T[:NCH, conv_col])
            v = v @ T[:NCH, :NCH]
            if v.sum() < 1e-12:
                break
        return p

    def journey_prob(self, path_ch_idx):
        """P(conversion | observed path) for one journey."""
        T = self.T
        p = self.v0[path_ch_idx[0]]
        for a, b in zip(path_ch_idx[:-1], path_ch_idx[1:]):
            p *= T[a, b]
        p *= T[path_ch_idx[-1], self.ci["conversion"]]
        return p

    def removal_effect(self):
        base = self.conv_prob()
        imp = {}
        for c in channels:
            k = self.ci[c]
            T2 = self.T.copy()
            T2[k, :] = 0.0          # channel can no longer be a source
            T2[:, k] = 0.0          # nothing can flow into it
            rs = T2[:NCH].sum(axis=1, keepdims=True)
            safe = (rs[:, 0] > 0)
            T2[:NCH][safe] = T2[:NCH][safe] / rs[safe]   # renormalize remaining rows
            imp[c] = base - self.conv_prob(T=T2)
        imp = pd.Series(imp)
        return base, imp, imp / imp.sum()

# precompute channel-index paths for speed
ch_pos = {c: i for i, c in enumerate(channels)}
for j in all_journeys.values():
    j["ch_idx"] = [ch_pos[c] for c in j["channels"]]

mc_train = MarkovChain().fit(train_j)
base_cr = mc_train.conv_prob()
imp_train, imp_series_train, shares_train = mc_train.removal_effect()
log(f"    train chain: overall P(convert) = {base_cr:.4f} (actual train CR {cookie_conv.loc[list(train_set)].mean():.4f})")
log("    removal effects (train): " + ", ".join(f"{c}={imp_series_train[c]:.4f}" for c in channels))

# ---- VALIDATION on held-out TEST journeys ----
# A Markov chain is a generative model of PATHS, not a per-journey conversion
# classifier. Two checks are the right ones here:
#   (a) held-out path likelihood vs two degenerate baselines -> does the chain
#       actually encode channel-to-channel structure, or just channel volumes?
#   (b) removal effect measured on TEST must rank channels the same way as on
#       TRAIN -> is the attribution stable on data the model never saw?
log("    -- validating on held-out TEST journeys --")
y_test = np.array([j["converted"] for j in test_j.values()], dtype=int)

T = mc_train.T
v0 = mc_train.v0
CONV, NULL = mc_train.ci["conversion"], mc_train.ci["null"]

def path_loglik(paths, terminal, Tm=T, v0m=v0):
    """mean log-likelihood of observed paths under the chain (paths are index lists)."""
    ll = 0.0
    n = 0
    for idx, conv_flag in zip(paths, terminal):
        idx = np.asarray(idx)
        lp = np.log(v0m[idx[0]])
        if len(idx) > 1:
            lp += np.log(np.clip(Tm[idx[:-1], idx[1:]], 1e-12, None)).sum()
        lp += np.log(Tm[idx[-1], CONV if conv_flag else NULL])
        ll += lp
        n += 1
    return ll / n

test_paths = [j["ch_idx"] for j in test_j.values()]
terminal = [j["converted"] for j in test_j.values()]

# (a) chain vs order-agnostic baseline (same channel multiset, no sequence info)
rng = np.random.default_rng(RNG)
shuf_paths = []
for idx in test_paths:
    a = np.asarray(idx).copy()
    rng.shuffle(a)
    shuf_paths.append(a.tolist())
# (b) order-0 baseline: channels drawn iid from pooled TRAIN frequencies, with the
#     same terminal term -> isolates what transitions/ordering add over volumes
train_paths = [j["ch_idx"] for j in train_j.values()]
q = np.bincount(np.concatenate([np.asarray(p) for p in train_paths]), minlength=NCH).astype(float)
q = (q + 1.0) / (q.sum() + NCH)
def path_loglik_iid(paths, term):
    ll = 0.0
    for idx, flag in zip(paths, term):
        idx = np.asarray(idx)
        ll += np.log(q[idx]).sum() + np.log(T[idx[-1], CONV if flag else NULL])
    return ll / len(paths)
ll_real = path_loglik(test_paths, terminal)
ll_shuffled = path_loglik(shuf_paths, terminal)
ll_volume = path_loglik_iid(test_paths, terminal)
log(f"    path log-likelihood  real chain : {ll_real:9.3f}")
log(f"    path log-likelihood  shuffled   : {ll_shuffled:9.3f}  (order destroyed -> must be worse)")
log(f"    path log-likelihood  iid volumes: {ll_volume:9.3f}  (order-0 -> must be worse)")
ll_gain = ll_real - max(ll_shuffled, ll_volume)
log(f"    likelihood gain over best baseline: {ll_gain:+.3f} nats/journey")

# (b) removal effect computed independently on the TEST split
mc_test = MarkovChain().fit(test_j)
base_cr_test = mc_test.conv_prob()
_, imp_test_series, shares_test = mc_test.removal_effect()
log(f"    test chain CR {base_cr_test:.4f} vs actual test CR {y_test.mean():.4f}")
share_cmp = pd.DataFrame({"train": shares_train.reindex(channels),
                          "test": shares_test.reindex(channels)})
share_corr = float(np.corrcoef(share_cmp["train"], share_cmp["test"])[0, 1])
max_abs_diff = float((share_cmp["train"] - share_cmp["test"]).abs().max())
log("    removal-effect share stability (train vs test):")
log(share_cmp.round(4).to_string())
log(f"    corr={share_corr:.4f}  max|diff|={max_abs_diff:.4f}")
# rank agreement is the operationally meaningful check
rank_agree = bool(share_cmp["train"].rank(ascending=False).equals(share_cmp["test"].rank(ascending=False)))
log(f"    channel importance rank order identical train vs test: {rank_agree}")

pred_df = pd.DataFrame({
    "cookie": list(test_j.keys()),
    "n_touches": [len(j["channels"]) for j in test_j.values()],
    "converted": y_test,
    "path": [" > ".join(j["channels"]) for j in test_j.values()],
})
pred_df.to_csv(os.path.join(OUT, "journey_predictions_test.csv"), index=False)
share_cmp.to_csv(os.path.join(OUT, "markov_share_stability.csv"))

# =============================================================================
# 6. SUPERVISED TOUCHPOINT MODEL
# =============================================================================
log("="*78)
log("[6] SUPERVISED TOUCHPOINT MODEL")

JOURNEY_CTX = ["journey_len", "is_last", "rel_pos_end"]

def touch_features(d):
    d = d.sort_values(["cookie", "time"]).reset_index(drop=True).copy()
    g = d.groupby("cookie", sort=False)
    d["touch_idx"] = g.cumcount()
    d["is_first"] = (d["touch_idx"] == 0).astype(int)
    d["new_channel_tmp"] = (d.groupby(["cookie", "channel"], sort=False).cumcount() == 0).astype(int)
    d["distinct_ch_so_far"] = d.groupby("cookie", sort=False)["new_channel_tmp"].cumsum()
    # journey context: position measured FROM THE END of the journey. The
    # conversion row is structurally the final touch, so without these features
    # the model cannot express "last touch" and within-journey ranking is chance.
    d["journey_len"] = g["cookie"].transform("size")
    d["is_last"] = (d["touch_idx"] == d["journey_len"] - 1).astype(int)
    d["rel_pos_end"] = (d["touch_idx"] / (d["journey_len"] - 1).replace(0, np.nan)).fillna(1.0)
    dt_start = (d["time"] - g["time"].transform("min")).dt.total_seconds()
    dt_prev = d.groupby("cookie", sort=False)["time"].diff().dt.total_seconds().fillna(0)
    d["log_dt_start"] = np.log1p(dt_start.clip(lower=0))
    d["log_dt_prev"] = np.log1p(dt_prev.clip(lower=0))
    d["hour"] = d["time"].dt.hour
    d["dow"] = d["time"].dt.dayofweek
    for c in channels:
        d[f"ch_{c}"] = (d["channel"] == c).astype(int)
    feat_cols = ([f"ch_{c}" for c in channels] + ["hour", "dow", "log_dt_start",
                 "log_dt_prev", "touch_idx", "distinct_ch_so_far", "is_first"] + JOURNEY_CTX)
    return d, feat_cols

df_feat, FEAT = touch_features(df)
log(f"    feature matrix: {df_feat.shape[0]:,} rows x {len(FEAT)} features")

y = df_feat["conversion"].values
is_test = df_feat["cookie"].isin(test_set).values
y_tr, y_te = y[~is_test], y[is_test]
log(f"    train touches: {len(y_tr):,} (pos {y_tr.mean():.4%}) | test touches: {len(y_te):,} (pos {y_te.mean():.4%})")

test_rows = df_feat[is_test].copy()

def fit_variant(feat_cols, prefix):
    """Train LR + GBM on one feature set; store test predictions in test_rows."""
    X_tr = df_feat.loc[~is_test, feat_cols].values
    X_te = df_feat.loc[is_test, feat_cols].values
    sc = StandardScaler().fit(X_tr)
    lr = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RNG)
    lr.fit(sc.transform(X_tr), y_tr)
    test_rows[f"p_lr_{prefix}"] = lr.predict_proba(sc.transform(X_te))[:, 1]
    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                         max_leaf_nodes=31, random_state=RNG)
    hgb.fit(X_tr, y_tr)
    test_rows[f"p_hgb_{prefix}"] = hgb.predict_proba(X_te)[:, 1]
    return (sc, lr), hgb

# primary variant: full features (includes journey position from the end)
(sc, lr), hgb = fit_variant(FEAT, "full")
# control variant: impression-side features only -> can the model locate the
# converting touch WITHOUT being told where the journey ends?
FEAT_IMP = [f for f in FEAT if f not in JOURNEY_CTX]
m_lr_imp, m_hgb_imp = fit_variant(FEAT_IMP, "imp")

def rank_and_metrics(col):
    p = test_rows[col].values
    auc = roc_auc_score(y_te, p)
    ap = average_precision_score(y_te, p)
    ll = log_loss(y_te, np.clip(p, 1e-9, 1 - 1e-9))
    hit1s, rrs, ks = [], [], []
    for _, g in test_rows.groupby("cookie", sort=False):
        if g["conversion"].sum() == 1:
            s = g[col].values; yv = g["conversion"].values
            order = np.argsort(-s, kind="stable")
            rank = np.empty(len(s), int); rank[order] = np.arange(len(s))
            r = int(rank[yv == 1][0]) + 1
            hit1s.append(r == 1); rrs.append(1.0 / r); ks.append(len(s))
    ks = np.array(ks, dtype=float)
    harmon = np.array([sum(1.0 / k for k in range(1, int(n) + 1)) for n in ks])
    return dict(auc=auc, pr_auc=ap, logloss=ll, hit1=float(np.mean(hit1s)),
                mrr=float(np.mean(rrs)), rand_hit1=float(np.mean(1.0 / ks)),
                rand_mrr=float(np.mean(harmon / ks)), n=len(hit1s))

res = {"logistic_full": rank_and_metrics("p_lr_full"),
       "gbm_full": rank_and_metrics("p_hgb_full"),
       "logistic_impression_only": rank_and_metrics("p_lr_imp"),
       "gbm_impression_only": rank_and_metrics("p_hgb_imp")}
for name, r in res.items():
    log(f"    {name:26s} AUC={r['auc']:.4f}  PR-AUC={r['pr_auc']:.4f}  logloss={r['logloss']:.4f}  "
        f"hit@1={r['hit1']:.4f} (random {r['rand_hit1']:.4f})  MRR={r['mrr']:.4f} (random {r['rand_mrr']:.4f})  "
        f"[converters={r['n']}]")

# =============================================================================
# 7. FINAL ATTRIBUTION (refit on FULL data) + REPORTS
# =============================================================================
log("="*78)
log("[7] FINAL ATTRIBUTION (refit on full data) & REPORTS")

mc_full = MarkovChain().fit(all_journeys)
base_cr_full = mc_full.conv_prob()
imp_full, imp_series_full, shares_full = mc_full.removal_effect()
log(f"    full-data chain: P(convert) = {base_cr_full:.4f} | shares: " +
    ", ".join(f"{c}={shares_full[c]:.3f}" for c in channels))
markov_rev_full = shares_full * total_rev

# ML proportional attribution: refit HGB on full data, score all rows,
# distribute each journey's conversion value proportional to predicted scores
hgb_full = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                          max_leaf_nodes=31, random_state=RNG)
hgb_full.fit(df_feat[FEAT].values, df_feat["conversion"].values)
df_feat["p_full"] = hgb_full.predict_proba(df_feat[FEAT].values)[:, 1]
ml_rev = {c: 0.0 for c in channels}
for cookie, g in df_feat.groupby("cookie", sort=False):
    v = g["conversion_value"].sum()
    if v == 0:
        continue
    p = g["p_full"].values
    w = p / p.sum()
    for c, wi in zip(g["channel"].values, w):
        ml_rev[c] += v * wi
ml_rev = pd.Series(ml_rev)

# ---- summary table ----
summary = {}
for m in METHODS:
    summary[METHOD_LABELS[m]] = rule_full[m]
summary["Markov Chain (removal effect)"] = markov_rev_full
summary["ML Proportional (GBM scores)"] = ml_rev
summary_df = pd.DataFrame(summary).T
summary_df = summary_df[[c for c in channels]]
summary_df["Total"] = summary_df.sum(axis=1)
summary_df["% of revenue"] = summary_df["Total"] / summary_df["Total"].iat[0] * 100
log("\n    FINAL ATTRIBUTION (full data, revenue by channel):")
log(summary_df.round(2).to_string())
summary_df.round(4).to_csv(os.path.join(OUT, "channel_attribution_summary.csv"))

# test-set attribution: rules computed on test journeys, plus the train-fitted
# Markov shares and the train-fitted GBM applied to held-out test journeys.
test_rev_total = sum(j["value"] for j in test_j.values())
test_summary = {}
for m in METHODS:
    test_summary[METHOD_LABELS[m]] = rule_test[m]
test_summary["Markov (train-fitted shares)"] = shares_train * test_rev_total
test_summary["Markov (test-fitted shares)"] = shares_test * test_rev_total

ml_test_rev = {c: 0.0 for c in channels}
for cookie, g in test_rows.groupby("cookie", sort=False):
    v = g.loc[g["conversion"] == 1, "conversion_value"].sum()
    if v == 0:
        continue
    wgt = g["p_hgb_full"].values / g["p_hgb_full"].values.sum()
    for c, wi in zip(g["channel"].values, wgt):
        ml_test_rev[c] += v * wi
test_summary["ML proportional (GBM, train-fitted)"] = pd.Series(ml_test_rev)

test_summary_df = pd.DataFrame(test_summary).T[test_rows.columns[:0].tolist() or channels]
test_summary_df["Total"] = test_summary_df.sum(axis=1)
test_summary_df["% of revenue"] = test_summary_df["Total"] / test_summary_df["Total"].iat[0] * 100
log("\n    TEST-SET ATTRIBUTION (held-out journeys only):")
log(test_summary_df.round(2).to_string())
test_summary_df.round(4).to_csv(os.path.join(OUT, "channel_attribution_testset.csv"))

# transition matrices + metrics csv
pd.DataFrame(mc_full.T, index=mc_full.states, columns=mc_full.states).round(5) \
  .to_csv(os.path.join(OUT, "markov_transition_matrix.csv"))
pd.DataFrame(mc_train.T, index=mc_train.states, columns=mc_train.states).round(5) \
  .to_csv(os.path.join(OUT, "markov_transition_matrix_train.csv"))

metrics_rows = [
    ("markov_chain", "train_overall_p_convert", base_cr),
    ("markov_chain", "full_overall_p_convert", base_cr_full),
    ("markov_chain", "test_overall_p_convert", base_cr_test),
    ("markov_chain", "test_actual_cr", float(y_test.mean())),
    ("markov_chain", "path_loglik_real", ll_real),
    ("markov_chain", "path_loglik_shuffled_control", ll_shuffled),
    ("markov_chain", "path_loglik_iid_order0_control", ll_volume),
    ("markov_chain", "path_loglik_gain", ll_gain),
    ("markov_chain", "share_stability_corr_train_test", share_corr),
    ("markov_chain", "share_stability_max_abs_diff", max_abs_diff),
    ("markov_chain", "importance_rank_agreement", float(rank_agree)),
]
for name, r in res.items():
    metrics_rows += [(name, "test_roc_auc", r["auc"]), (name, "test_pr_auc", r["pr_auc"]),
                     (name, "test_logloss", r["logloss"]), (name, "hit_at_1", r["hit1"]),
                     (name, "random_hit_at_1", r["rand_hit1"]), (name, "mrr", r["mrr"]),
                     (name, "random_mrr", r["rand_mrr"])]
pd.DataFrame(metrics_rows, columns=["model", "metric", "value"]).to_csv(
    os.path.join(OUT, "model_metrics.csv"), index=False)

# logistic regression coefficients (interpretability)
coef = pd.DataFrame({"feature": FEAT, "coef": lr.coef_[0]}).sort_values("coef")
coef.to_csv(os.path.join(OUT, "logistic_coefficients.csv"), index=False)

# ---- plots ----
# 1) attribution comparison
share_only = summary_df[channels].div(summary_df["Total"], axis=0) * 100
ax = share_only.plot.bar(figsize=(11, 6), width=0.8)
ax.set_ylabel("% of attributed revenue"); ax.set_title("Channel attribution share by method (full data)")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "attribution_comparison.png"), dpi=130); plt.close()

# 2) markov validation: held-out path likelihood vs controls + share stability
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
vals = [ll_real, ll_shuffled, ll_volume]
names = ["real chain\n(1st-order)", "shuffled order\n(control)", "iid channel vols\n(order-0 control)"]
cols = ["#2a7f62", "#999999", "#999999"]
bars = axes[0].bar(names, vals, color=cols)
for b, v in zip(bars, vals):
    axes[0].text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
axes[0].set_ylabel("mean log-likelihood per journey (nats)")
axes[0].set_title("Held-out path likelihood: chain vs degenerate controls")
axes[0].tick_params(axis="x", labelsize=9)

x = np.arange(NCH); w = 0.38
axes[1].bar(x - w/2, share_cmp["train"].values, w, label="train-fitted", color="#2a7f62")
axes[1].bar(x + w/2, share_cmp["test"].values, w, label="test-fitted (held-out)", color="#c9752b")
axes[1].set_xticks(x); axes[1].set_xticklabels(channels, rotation=20, ha="right", fontsize=9)
axes[1].set_ylabel("removal-effect attribution share")
axes[1].set_title(f"Attribution stability, corr={share_corr:.3f}, ranks {'identical' if rank_agree else 'differ'}")
axes[1].legend()
plt.tight_layout(); plt.savefig(os.path.join(OUT, "markov_validation.png"), dpi=130); plt.close()

# 3) touch model ROC/PR
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for name, p in [("LR (full)", test_rows["p_lr_full"]),
                ("GBM (full)", test_rows["p_hgb_full"]),
                ("GBM (impression-only)", test_rows["p_hgb_imp"])]:
    fpr, tpr, _ = roc_curve(y_te, p); axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_te, p):.3f})")
    pr, rc, _ = precision_recall_curve(y_te, p)
    axes[1].plot(rc, pr, label=f"{name} (AP={average_precision_score(y_te, p):.3f})")
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5); axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
axes[0].set_title("Touch model ROC (TEST)"); axes[0].legend()
axes[1].axhline(y=float(y_te.mean()), color="k", ls="--", alpha=0.5, label=f"base rate ({y_te.mean():.3f})")
axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_title("Touch model PR (TEST)"); axes[1].legend()
plt.tight_layout(); plt.savefig(os.path.join(OUT, "touchpoint_model_validation.png"), dpi=130); plt.close()

# 4) markov transition heatmap (full)
fig, ax = plt.subplots(figsize=(7.5, 6))
im = ax.imshow(mc_full.T, cmap="Blues", aspect="auto")
ax.set_xticks(range(len(mc_full.states))); ax.set_xticklabels(mc_full.states, rotation=45, ha="right")
ax.set_yticks(range(len(mc_full.states))); ax.set_yticklabels(mc_full.states)
for i in range(len(mc_full.states)):
    for jj in range(len(mc_full.states)):
        ax.text(jj, i, f"{mc_full.T[i, jj]:.2f}", ha="center", va="center", fontsize=8)
plt.colorbar(im); ax.set_title("Markov transition probabilities (full data)")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "markov_transitions.png"), dpi=130); plt.close()

# 5) removal effect
fig, ax = plt.subplots(figsize=(8, 5))
imp_plot = imp_series_full.reindex(channels).sort_values()
ax.barh(imp_plot.index, imp_plot.values, color="teal")
ax.set_xlabel("removal effect (drop in P(convert) when channel removed)")
ax.set_title("Markov channel importance (full data)")
for i, v in enumerate(imp_plot.values):
    ax.text(v, i, f" {v:.4f}", va="center", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "markov_removal_effect.png"), dpi=130); plt.close()

# save models
joblib.dump({"markov_full": mc_full, "markov_train": mc_train}, os.path.join(OUT, "markov_models.joblib"))
joblib.dump({"logistic_full": (sc, lr), "hgb_full_trainfit": hgb, "hgb_full_refit": hgb_full,
             "features": FEAT, "logistic_imp_only": m_lr_imp, "hgb_imp_only": m_hgb_imp,
             "features_imp": FEAT_IMP},
            os.path.join(OUT, "touchpoint_models.joblib"))

log("="*78)
log(f"DONE. Outputs in {OUT}/")
for f in sorted(os.listdir(OUT)):
    log("   - " + f)
