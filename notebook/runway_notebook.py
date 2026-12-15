# %% [markdown]
# # Runway: from predicted adoption wait to a costed fundraising goal
#
# Runway helps a rescuer answer two questions donors always ask: *how much does this animal need, and for how long?*
# A classical model trained on the PetFinder.my adoption starter data predicts how long a listed animal is likely to wait.
# The app turns that distribution into a care budget (days of food and basic care plus missing vet procedures) and ranks
# listing fixes by how much waiting time and money they are associated with saving.
#
# This notebook is the single source of truth for the model that runs in the browser. It:
#
# 1. checks the starter data and fixes a leakage-safe validation scheme (grouped by rescuer),
# 2. compares baselines with the deployed model and reports honest error analysis,
# 3. tests whether the Pawpularity photo-composition flags are worth shipping,
# 4. measures duplicate descriptions across rescuers to set the anti-abuse threshold,
# 5. simulates funds raised against hosting and inference cost per 1,000 active users,
# 6. exports the model, parity test vectors and metrics consumed by the web app.
#
# Everything runs on CPU in a few minutes. No internet access is needed and the live PetFinder.my site is never contacted.

# %%
import glob
import json
import math
import os
import re
import time
import zlib
from collections import defaultdict

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import cohen_kappa_score, confusion_matrix, log_loss, mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

SEED = 42
np.random.seed(SEED)
DATA_ROOT = os.environ.get("RUNWAY_DATA_ROOT", "/kaggle/input")
OUT = os.environ.get("RUNWAY_OUT", "/kaggle/working")
os.makedirs(os.path.join(OUT, "web_model"), exist_ok=True)
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
pd.set_option("display.width", 140)
print("lightgbm", lgb.__version__, "| pandas", pd.__version__)

# %% [markdown]
# ## 1. Locate the starter data
# Files are found by their columns rather than by a fixed path, so the notebook works whether the datasets are attached
# at the top level of `/kaggle/input` or nested inside the competition folder.

# %%
def find_csv(required_cols, name_hint=None):
    hits = []
    for path in glob.glob(os.path.join(DATA_ROOT, "**", "*.csv"), recursive=True):
        if name_hint and os.path.basename(path) != name_hint:
            continue
        try:
            cols = pd.read_csv(path, nrows=0).columns
        except Exception:
            continue
        if set(required_cols) <= set(cols):
            hits.append(path)
    if not hits:
        raise FileNotFoundError(f"No CSV under {DATA_ROOT} with columns {required_cols}")
    return sorted(hits, key=lambda p: ("test" in p.lower(), len(p)))[0]

ADOPT_PATH = find_csv(["AdoptionSpeed", "RescuerID", "Description", "PhotoAmt"])
PAW_PATH = find_csv(["Pawpularity", "Subject Focus", "Blur"])
BREED_PATH = find_csv(["BreedID", "BreedName"])
COLOR_PATH = find_csv(["ColorID", "ColorName"])
STATE_PATH = find_csv(["StateID", "StateName"])
for p in [ADOPT_PATH, PAW_PATH, BREED_PATH, COLOR_PATH, STATE_PATH]:
    print(p)

df = pd.read_csv(ADOPT_PATH)
paw = pd.read_csv(PAW_PATH)
breeds = pd.read_csv(BREED_PATH)
colors = pd.read_csv(COLOR_PATH)
states = pd.read_csv(STATE_PATH)
df["Description"] = df["Description"].fillna("").astype(str)
print(df.shape, paw.shape)

# %% [markdown]
# ## 2. What the data says before any model
# `AdoptionSpeed` is an ordinal band: 0 = adopted the day it was listed, 1 = within 1-7 days, 2 = 8-30 days,
# 3 = 31-90 days, 4 = no adoption after 100 days. Rescuer concentration matters for validation: a handful of
# rescuers post a large share of listings, often with templated descriptions.

# %%
BAND_LABELS = ["same day", "1-7 days", "8-30 days", "31-90 days", "100+ days"]
BAND_DAYS = [0.0, 4.0, 19.0, 60.5, 120.0]  # band midpoints; 120 is an assumed value for "not adopted after 100 days"

y = df["AdoptionSpeed"].astype(int).values
dist = pd.Series(y).value_counts(normalize=True).sort_index()
rescuer_counts = df["RescuerID"].value_counts()
top10_share = rescuer_counts.head(10).sum() / len(df)
nonascii = df["Description"].map(lambda s: sum(ord(c) > 127 for c in s) / max(1, len(s)))

eda = {
    "n_listings": int(len(df)),
    "n_rescuers": int(df["RescuerID"].nunique()),
    "top10_rescuer_share": float(top10_share),
    "share_single_listing_rescuers": float((rescuer_counts == 1).sum() / df["RescuerID"].nunique()),
    "band_share": [float(dist.get(k, 0.0)) for k in range(5)],
    "share_no_adoption_100d": float(dist.get(4, 0.0)),
    "share_empty_description": float((df["Description"].str.strip() == "").mean()),
    "share_mostly_non_latin_description": float((nonascii > 0.3).mean()),
    "share_dogs": float((df["Type"] == 1).mean()),
    "median_photos": float(df["PhotoAmt"].median()),
}
print(json.dumps(eda, indent=2))

fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
axes[0].bar(BAND_LABELS, eda["band_share"], color="#3b6e8f")
axes[0].set_title("Adoption speed bands")
axes[0].tick_params(axis="x", rotation=30)
photo_curve = df.assign(p=df["PhotoAmt"].clip(0, 10)).groupby("p")["AdoptionSpeed"].apply(lambda s: (s == 4).mean())
axes[1].plot(photo_curve.index, photo_curve.values, marker="o", color="#c0583a")
axes[1].set_title("Share not adopted after 100 days, by photo count")
axes[1].set_xlabel("photos (10 = 10+)")
age_curve = df.assign(a=pd.cut(df["Age"], [-1, 2, 6, 12, 36, 300])).groupby("a", observed=True)["AdoptionSpeed"].mean()
axes[2].bar([str(i) for i in age_curve.index], age_curve.values, color="#6a8f3b")
axes[2].set_title("Mean band by age (months)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figures", "eda.png"), dpi=120)
plt.show()

# %% [markdown]
# ## 3. Features the browser can compute
# Only fields a rescuer types into the app are used. The PetFinder.my sentiment and image-API metadata files are
# deliberately left out: the app cannot call those paid APIs for a new listing, and training on features that are
# unavailable at serving time would overstate quality. `RescuerID` is never a feature in the deployed model; its
# effect is measured separately as an ablation.
#
# The same arithmetic is implemented in `web/runway-model.js`; the parity vectors exported at the end check that the
# two implementations agree.

# %%
BREED_MIXED = 307
CAT_FEATURES = ["Breed1", "State", "Color1"]
NUM_FEATURES = ["Type", "Age", "Breed2", "Gender", "Color2", "Color3", "MaturitySize", "FurLength",
                "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "VideoAmt", "PhotoAmt"]
DERIVED = ["is_mixed", "n_colors", "fee_per_pet", "has_name", "desc_chars", "desc_words", "desc_nonlatin"]
TEXT_FEATURE = "text_score"
BASE_FEATURES = CAT_FEATURES + NUM_FEATURES + DERIVED


def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    for c in CAT_FEATURES + NUM_FEATURES:
        out[c] = pd.to_numeric(frame[c], errors="coerce").fillna(0).astype(float)
    out["is_mixed"] = ((out["Breed1"] == BREED_MIXED) | ((out["Breed2"] > 0) & (out["Breed2"] != out["Breed1"]))).astype(float)
    out["n_colors"] = ((out["Color1"] > 0).astype(int) + (out["Color2"] > 0) + (out["Color3"] > 0)).astype(float)
    out["fee_per_pet"] = out["Fee"] / out["Quantity"].clip(lower=1)
    name = frame["Name"].fillna("").astype(str).str.strip() if "Name" in frame else pd.Series("", index=frame.index)
    out["has_name"] = (name != "").astype(float)
    desc = frame["Description"].fillna("").astype(str)
    out["desc_chars"] = desc.map(len).astype(float)
    out["desc_words"] = desc.map(lambda s: len(s.split())).astype(float)
    out["desc_nonlatin"] = desc.map(lambda s: sum(ord(c) > 127 for c in s) / len(s) if len(s) else 0.0)
    for c in CAT_FEATURES:
        out[c] = out[c].astype(int)
    return out


TOKEN_RE = re.compile(r"[^\W_]+")


def tokenize(text: str):
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) >= 2]


def make_vectorizer():
    return TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False, sublinear_tf=True,
                           min_df=3, max_features=5000, dtype=np.float64)


X_base = make_features(df)
texts = df["Description"].values
groups = df["RescuerID"].values
print(X_base.shape)
X_base.describe().T[["mean", "min", "max"]].head(12)

# %% [markdown]
# ## 4. Validation design
# Listings from the same rescuer share writing style and often whole paragraphs. A random split lets the model
# recognise the rescuer instead of the animal, which inflates every metric. All headline numbers therefore use
# **5-fold GroupKFold by RescuerID**: no rescuer appears in both training and validation. The text model is nested
# inside each outer fold (its own inner grouped folds) so the text score used by the tree model is always out-of-fold.
#
# Metrics:
# * **QWK** (quadratic weighted kappa), the metric of the original adoption competition;
# * **multiclass log loss**, which matters more here because the app uses the full probability distribution;
# * **MAE in days**, using band midpoints, the unit a donor actually sees;
# * **Brier score** for P(not adopted after 100 days), the probability that drives the largest goals.

# %%
N_CLASSES = 5
LGB_PARAMS = dict(objective="multiclass", num_class=N_CLASSES, learning_rate=0.03, num_leaves=15,
                  min_data_in_leaf=40, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=1.0, cat_smooth=10, cat_l2=10, max_cat_to_onehot=4, seed=SEED,
                  deterministic=True, force_row_wise=True, num_threads=4, verbose=-1)
MAX_ROUNDS = 3000


def expected_days(proba):
    return proba @ np.array(BAND_DAYS)


def expected_band(proba):
    return proba @ np.arange(N_CLASSES)


def evaluate(y_true, proba):
    proba = np.clip(proba, 1e-9, 1)
    proba = proba / proba.sum(1, keepdims=True)
    exp_band = np.clip(np.rint(expected_band(proba)), 0, 4).astype(int)
    days_true = np.array(BAND_DAYS)[y_true]
    return {
        "qwk_argmax": float(cohen_kappa_score(y_true, proba.argmax(1), weights="quadratic")),
        "qwk_expected": float(cohen_kappa_score(y_true, exp_band, weights="quadratic")),
        "logloss": float(log_loss(y_true, proba, labels=list(range(N_CLASSES)))),
        "mae_days": float(np.mean(np.abs(expected_days(proba) - days_true))),
        "brier_100d": float(np.mean((proba[:, 4] - (y_true == 4)) ** 2)),
    }


def text_scores(train_idx, apply_idx, inner_groups=None):
    """Fit TF-IDF + ridge on train_idx; return (OOF scores for train_idx, scores for apply_idx)."""
    oof = np.zeros(len(train_idx))
    inner = GroupKFold(n_splits=5) if inner_groups is not None else KFold(5, shuffle=True, random_state=SEED)
    split_groups = inner_groups if inner_groups is not None else None
    for a, b in inner.split(train_idx, groups=split_groups):
        vec = make_vectorizer()
        Xa = vec.fit_transform(texts[train_idx[a]])
        ridge = Ridge(alpha=3.0).fit(Xa, y[train_idx[a]])
        oof[b] = ridge.predict(vec.transform(texts[train_idx[b]]))
    vec = make_vectorizer()
    ridge = Ridge(alpha=3.0).fit(vec.fit_transform(texts[train_idx]), y[train_idx])
    return oof, ridge.predict(vec.transform(texts[apply_idx]))


def fit_lgb(Xtr, ytr, gtr, rounds=None):
    if rounds is None:
        es_split = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED) if gtr is not None \
            else StratifiedKFold(7, shuffle=True, random_state=SEED)
        a, b = next(es_split.split(Xtr, ytr, groups=gtr))
        dtr = lgb.Dataset(Xtr.iloc[a], ytr[a], categorical_feature=[c for c in CAT_FEATURES if c in Xtr])
        dva = lgb.Dataset(Xtr.iloc[b], ytr[b], reference=dtr)
        booster = lgb.train(LGB_PARAMS, dtr, MAX_ROUNDS, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(150, verbose=False)])
        rounds = booster.best_iteration
    dall = lgb.Dataset(Xtr, ytr, categorical_feature=[c for c in CAT_FEATURES if c in Xtr])
    return lgb.train(LGB_PARAMS, dall, rounds), rounds


def run_cv(feature_cols, use_text, splitter="group", extra=None):
    split = GroupKFold(n_splits=5) if splitter == "group" else StratifiedKFold(5, shuffle=True, random_state=SEED)
    proba = np.zeros((len(df), N_CLASSES))
    rounds_used = []
    X = X_base[feature_cols].copy()
    if extra is not None:
        X = pd.concat([X, extra], axis=1)
    for tr, va in split.split(X, y, groups=groups if splitter == "group" else None):
        Xtr, Xva = X.iloc[tr].copy(), X.iloc[va].copy()
        if use_text:
            oof_tr, va_score = text_scores(tr, va, groups[tr] if splitter == "group" else None)
            Xtr[TEXT_FEATURE], Xva[TEXT_FEATURE] = oof_tr, va_score
        booster, r = fit_lgb(Xtr, y[tr], groups[tr] if splitter == "group" else None)
        rounds_used.append(r)
        proba[va] = booster.predict(Xva)
    return proba, rounds_used

# %% [markdown]
# ## 5. Baselines and the deployed model
# * **Prior**: every listing gets the training-set band frequencies. Any useful model must beat this on log loss.
# * **Logistic regression** on one-hot tabular fields, a strong and cheap linear baseline.
# * **LightGBM, tabular only**.
# * **LightGBM, tabular + text score** (deployed).

# %%
t0 = time.time()
results, oof_store = {}, {}

prior = np.zeros((len(df), N_CLASSES))
for tr, va in GroupKFold(n_splits=5).split(X_base, y, groups=groups):
    prior[va] = np.bincount(y[tr], minlength=N_CLASSES) / len(tr)
results["Prior (band frequencies)"] = evaluate(y, prior)

logit = np.zeros((len(df), N_CLASSES))
ohe_cols = CAT_FEATURES + ["Type", "Gender", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health"]
num_cols = ["Age", "Quantity", "fee_per_pet", "PhotoAmt", "VideoAmt", "desc_words", "is_mixed"]
for tr, va in GroupKFold(n_splits=5).split(X_base, y, groups=groups):
    enc = OneHotEncoder(handle_unknown="ignore", min_frequency=20)
    def design(idx, fit=False):
        cat = enc.fit_transform(X_base.iloc[idx][ohe_cols]) if fit else enc.transform(X_base.iloc[idx][ohe_cols])
        num = np.log1p(X_base.iloc[idx][num_cols].clip(lower=0).values)
        return np.hstack([cat.toarray(), num])
    clf = LogisticRegression(max_iter=2000, C=0.5).fit(design(tr, True), y[tr])
    logit[va] = clf.predict_proba(design(va))
results["Logistic regression (tabular)"] = evaluate(y, logit)

oof_store["tab"], _ = run_cv(BASE_FEATURES, use_text=False)
results["LightGBM (tabular)"] = evaluate(y, oof_store["tab"])

oof_store["final"], final_rounds = run_cv(BASE_FEATURES, use_text=True)
results["LightGBM (tabular + text) - deployed"] = evaluate(y, oof_store["final"])

results_df = pd.DataFrame(results).T
print(f"{time.time() - t0:.0f}s")
results_df.round(4)

# %% [markdown]
# ## 6. Two checks that keep the numbers honest
# **Leakage check**: the same deployed pipeline scored with a random stratified split.
# **Rescuer-volume ablation**: adding the rescuer's listing count, a feature PetFinder.my could supply inside an
# integrated add-on but a standalone browser app cannot. Both are reported, neither is used in the headline.

# %%
oof_store["random"], _ = run_cv(BASE_FEATURES, use_text=True, splitter="random")
leak = evaluate(y, oof_store["random"])
rescuer_volume = pd.DataFrame({"rescuer_listings": df.groupby("RescuerID")["PetID"].transform("count").astype(float)})
oof_store["rescuer"], _ = run_cv(BASE_FEATURES, use_text=True, extra=rescuer_volume)
ablation = evaluate(y, oof_store["rescuer"])
checks_df = pd.DataFrame({"Deployed, grouped CV": results["LightGBM (tabular + text) - deployed"],
                          "Same pipeline, random CV": leak,
                          "Grouped CV + rescuer volume": ablation}).T
checks_df.round(4)

# %% [markdown]
# ## 7. Error analysis
# Where does the deployed model fail? Confusion matrix, segment metrics and calibration of the
# "not adopted after 100 days" probability, which drives the largest goals in the app.

# %%
P = oof_store["final"]
pred = P.argmax(1)
cm = pd.DataFrame(confusion_matrix(y, pred, labels=range(5)), index=[f"true {b}" for b in BAND_LABELS],
                  columns=[f"pred {b}" for b in BAND_LABELS])
display(cm)

seg = pd.DataFrame({
    "species": np.where(df["Type"] == 1, "dog", "cat"),
    "age": pd.cut(df["Age"], [-1, 3, 12, 300], labels=["<=3 mo", "4-12 mo", ">12 mo"]).astype(str),
    "description": np.where(nonascii > 0.3, "mostly non-Latin", np.where(df["Description"].str.len() < 50, "short/empty", "Latin text")),
    "rescuer size": pd.cut(df.groupby("RescuerID")["PetID"].transform("count"), [0, 1, 10, 10**6],
                           labels=["1 listing", "2-10", "11+"]).astype(str),
})
rows = []
for col in seg.columns:
    for val, idx in seg.groupby(col).groups.items():
        idx = np.asarray(list(idx))
        if len(idx) < 30 or len(np.unique(y[idx])) < 2:
            continue
        m = evaluate(y[idx], P[idx])
        rows.append({"segment": col, "value": val, "n": len(idx), "qwk": m["qwk_argmax"],
                     "logloss": m["logloss"], "mae_days": m["mae_days"]})
segment_df = pd.DataFrame(rows).sort_values(["segment", "n"], ascending=[True, False])
display(segment_df.round(3))

bins = np.linspace(0, 1, 11)
which = np.clip(np.digitize(P[:, 4], bins) - 1, 0, 9)
calib = pd.DataFrame({"p": P[:, 4], "hit": (y == 4).astype(float), "bin": which}).groupby("bin").agg(
    predicted=("p", "mean"), observed=("hit", "mean"), n=("p", "size"))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot([0, 1], [0, 1], "--", color="grey")
ax[0].plot(calib["predicted"], calib["observed"], marker="o", color="#3b6e8f")
ax[0].set_title("Calibration: P(not adopted after 100 days)")
ax[0].set_xlabel("predicted")
ax[0].set_ylabel("observed")
ax[1].hist(expected_days(P), bins=40, color="#c0583a")
ax[1].set_title("Out-of-fold expected wait (days)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figures", "calibration.png"), dpi=120)
plt.show()
ece = float(np.sum(calib["n"] * np.abs(calib["predicted"] - calib["observed"])) / len(df))
worst_segment = segment_df.sort_values("qwk").iloc[0]
print("Expected calibration error, 100+ day band:", round(ece, 4))
print("Weakest segment:", worst_segment.to_dict())

# %% [markdown]
# ## 8. From probabilities to a budget
# Expected days = sum over bands of P(band) x band midpoint. The care budget is
# `expected days x daily cost x quantity + one-off procedures still missing`.
# Unit costs are editable defaults in the app (a rescuer replaces them with their own vet's prices); they are
# assumptions for illustration, not measured prices.

# %%
COSTS_RM = {
    "daily": {"dog": 7.0, "cat": 4.0},
    "vaccination": {"dog": 80.0, "cat": 60.0},
    "deworming": {"dog": 20.0, "cat": 15.0},
    "sterilization": {"dog": 300.0, "cat": 180.0},
    "health_check": {"1": 0.0, "2": 100.0, "3": 300.0},
}


def care_budget(frame, proba):
    sp = np.where(frame["Type"].values == 1, "dog", "cat")
    qty = frame["Quantity"].clip(lower=1).values
    daily = np.array([COSTS_RM["daily"][s] for s in sp])
    days = expected_days(proba)
    one_off = np.zeros(len(frame))
    for field, key in [("Vaccinated", "vaccination"), ("Dewormed", "deworming"), ("Sterilized", "sterilization")]:
        need = frame[field].values != 1
        one_off += need * np.array([COSTS_RM[key][s] for s in sp]) * qty
    one_off += np.array([COSTS_RM["health_check"][str(int(h))] if str(int(h)) in COSTS_RM["health_check"] else 0.0
                         for h in frame["Health"].values])
    return days * daily * qty + one_off, days


goal_rm, exp_days = care_budget(df, P)
goal_summary = {"median_goal_rm": float(np.median(goal_rm)), "p25_goal_rm": float(np.percentile(goal_rm, 25)),
                "p75_goal_rm": float(np.percentile(goal_rm, 75)), "median_expected_days": float(np.median(exp_days))}
print(goal_summary)

# %% [markdown]
# ## 9. What-if effects (associations, not causal claims)
# The app ranks listing fixes by the change in predicted wait when one field is changed and everything else is held
# fixed. These are model associations: animals with more photos may also differ in ways the data does not record.
# The app words them as "listings like this one with ... were adopted faster", never as guarantees.

# %%
def what_if_effects(booster, X, proba_ref):
    base_days = expected_days(proba_ref)
    scenarios = {
        "photos: 0-2 -> 5": (X["PhotoAmt"] <= 2, lambda Z: Z.assign(PhotoAmt=5.0)),
        "add a video": (X["VideoAmt"] == 0, lambda Z: Z.assign(VideoAmt=1.0)),
        "vaccinated: no/unsure -> yes": (X["Vaccinated"] != 1, lambda Z: Z.assign(Vaccinated=1.0)),
        "sterilized: no/unsure -> yes": (X["Sterilized"] != 1, lambda Z: Z.assign(Sterilized=1.0)),
        "fee -> free": (X["Fee"] > 0, lambda Z: Z.assign(Fee=0.0, fee_per_pet=0.0)),
    }
    out = []
    for name, (mask, change) in scenarios.items():
        if mask.sum() < 20:
            continue
        Z = change(X[mask].copy())
        delta = expected_days(booster.predict(Z)) - base_days[mask.values]
        out.append({"change": name, "n_eligible": int(mask.sum()), "mean_days_saved": float(-delta.mean()),
                    "share_improved": float((delta < 0).mean())})
    return pd.DataFrame(out)

# %% [markdown]
# ## 10. Is a photo-composition score worth shipping?
# The Pawpularity starter data has 12 binary composition flags per photo. If they predicted engagement, a cheap
# "photo checklist score" would be an easy premium feature. We test that before building it.

# %%
flag_cols = [c for c in paw.columns if c not in ("Id", "Pawpularity")]
yp = paw["Pawpularity"].values.astype(float)
paw_rows = []
kf = KFold(5, shuffle=True, random_state=SEED)
for name in ["mean baseline", "ridge on flags", "LightGBM on flags"]:
    pred_p = np.zeros(len(paw))
    for tr, va in kf.split(paw):
        if name == "mean baseline":
            pred_p[va] = yp[tr].mean()
        elif name == "ridge on flags":
            pred_p[va] = Ridge(alpha=1.0).fit(paw.iloc[tr][flag_cols], yp[tr]).predict(paw.iloc[va][flag_cols])
        else:
            m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=8, min_child_samples=50,
                                  random_state=SEED, verbose=-1)
            pred_p[va] = m.fit(paw.iloc[tr][flag_cols], yp[tr]).predict(paw.iloc[va][flag_cols])
    paw_rows.append({"model": name, "rmse": float(math.sqrt(mean_squared_error(yp, pred_p)))})
paw_df = pd.DataFrame(paw_rows)
paw_flag_best = float(paw_df.rmse.iloc[1:].min())
paw_gain_pct = float(100 * (paw_df.rmse.iloc[0] - paw_flag_best) / paw_df.rmse.iloc[0])
display(paw_df.round(3))
print(f"Best flag model vs mean baseline: {paw_gain_pct:+.2f}% RMSE improvement")

# %% [markdown]
# ## 11. Duplicate descriptions across rescuers (anti-abuse threshold)
# A fundraising page that copies another rescuer's description is the cheapest fraud pattern. The worker that stores
# campaigns computes a 64-value MinHash of character 5-grams and compares it with existing campaigns. The same hash is
# implemented here (CRC32 of each shingle, then 64 seeded 32-bit mixers), so we can see how often near-duplicates occur
# across different rescuers in real listings and pick a threshold that flags copies without flagging templates
# reused by the same rescuer.

# %%
MH_K, MH_SHINGLE, MH_MIN_CHARS = 64, 5, 80
MH_SEEDS = np.array([(0x9E3779B1 * (i + 1)) & 0xFFFFFFFF for i in range(MH_K)], dtype=np.uint64)
M32 = np.uint64(0xFFFFFFFF)


def normalize_text(s: str) -> str:
    return " ".join(tokenize(s))


def mix32(x, seed):
    h = (x ^ seed) & M32
    h = (h * np.uint64(0x85EBCA6B)) & M32
    h ^= h >> np.uint64(13)
    h = (h * np.uint64(0xC2B2AE35)) & M32
    h ^= h >> np.uint64(16)
    return h


def minhash(text: str):
    t = normalize_text(text)
    if len(t) < MH_MIN_CHARS:
        return None
    sh = {t[i:i + MH_SHINGLE] for i in range(len(t) - MH_SHINGLE + 1)}
    base = np.fromiter((zlib.crc32(s.encode("utf-8")) for s in sh), dtype=np.uint64, count=len(sh))
    return mix32(base[None, :], MH_SEEDS[:, None]).min(axis=1).astype(np.uint32)


sigs = {i: minhash(t) for i, t in enumerate(texts)}
sigs = {i: s for i, s in sigs.items() if s is not None}
buckets = defaultdict(list)
for i, s in sigs.items():
    for b in range(16):
        buckets[(b, s[b * 4:(b + 1) * 4].tobytes())].append(i)
pairs = set()
for members in buckets.values():
    if 1 < len(members) <= 200:
        for a_i in range(len(members)):
            for b_i in range(a_i + 1, len(members)):
                pairs.add((members[a_i], members[b_i]))
dup_rows = [(a, b, float((sigs[a] == sigs[b]).mean()), groups[a] == groups[b]) for a, b in pairs]
dup = pd.DataFrame(dup_rows, columns=["a", "b", "jaccard", "same_rescuer"])
threshold_table = []
for thr in [0.6, 0.7, 0.8, 0.9]:
    d = dup[dup.jaccard >= thr]
    cross = d[~d.same_rescuer]
    threshold_table.append({"threshold": thr, "pairs_same_rescuer": int(d.same_rescuer.sum()),
                            "pairs_cross_rescuer": int(len(cross)),
                            "listings_flagged_cross": int(len(set(cross.a) | set(cross.b))),
                            "share_listings_flagged": float(len(set(cross.a) | set(cross.b)) / len(df))})
threshold_df = pd.DataFrame(threshold_table)
DUP_THRESHOLD = 0.8
dup_stats = threshold_df[threshold_df.threshold == DUP_THRESHOLD].iloc[0].to_dict()
display(threshold_df)

# %% [markdown]
# ## 12. Final model and browser export
# The final text model is fit on all listings; the tree model is trained on out-of-fold text scores (grouped by
# rescuer) for the median number of rounds selected during cross-validation. Trees are exported to a compact JSON
# walked by ~60 lines of JavaScript, so inference costs nothing on the server.

# %%
all_idx = np.arange(len(df))
oof_text_all, _ = text_scores(all_idx, all_idx[:1], groups)
vec_final = make_vectorizer()
ridge_final = Ridge(alpha=3.0).fit(vec_final.fit_transform(texts), y)
X_final = X_base[BASE_FEATURES].copy()
X_final[TEXT_FEATURE] = oof_text_all
FEATURES = list(X_final.columns)
n_rounds = int(np.median(final_rounds))
booster_final, _ = fit_lgb(X_final, y, groups, rounds=n_rounds)
whatif_df = what_if_effects(booster_final, X_final, booster_final.predict(X_final))
display(whatif_df.round(3))

importance = pd.Series(booster_final.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
importance_share = (importance / importance.sum()).round(4)
display(importance_share.head(10))


def export_tree(node, nodes, leaves):
    if "leaf_value" in node:
        leaves.append(float(node["leaf_value"]))
        return -len(leaves)
    idx = len(nodes)
    nodes.append(None)
    left = export_tree(node["left_child"], nodes, leaves)
    right = export_tree(node["right_child"], nodes, leaves)
    is_cat = node["decision_type"] == "=="
    thr = [int(v) for v in str(node["threshold"]).split("||")] if is_cat else float(node["threshold"])
    nodes[idx] = [int(node["split_feature"]), thr, left, right, int(bool(node["default_left"])),
                  {"None": 0, "Zero": 1, "NaN": 2}[node["missing_type"]], int(is_cat)]
    return idx


dump = booster_final.dump_model()
trees = []
for t in dump["tree_info"]:
    nodes, leaves = [], []
    root = export_tree(t["tree_structure"], nodes, leaves)
    trees.append({"r": root, "n": nodes, "l": leaves})

vocab = vec_final.vocabulary_
terms = sorted(vocab, key=vocab.get)
coef = ridge_final.coef_


def label_table(frame, id_col, name_col, extra=None):
    cols = [id_col, name_col] + ([extra] if extra else [])
    return frame[cols].values.tolist()


model_json = {
    "version": time.strftime("%Y-%m-%d"),
    "features": FEATURES,
    "categorical": CAT_FEATURES,
    "num_class": N_CLASSES,
    "trees": trees,
    "text": {"terms": terms, "idf": [float(v) for v in vec_final.idf_],
             "coef": [float(coef[vocab[t]]) for t in terms],
             "intercept": float(ridge_final.intercept_), "min_len": 2},
    "bands": {"labels": BAND_LABELS, "days": BAND_DAYS},
    "costs_rm": COSTS_RM,
    "dup_threshold": DUP_THRESHOLD,
    "labels": {"breeds": label_table(breeds, "BreedID", "BreedName", "Type"),
               "colors": label_table(colors, "ColorID", "ColorName"),
               "states": label_table(states, "StateID", "StateName")},
}
model_path = os.path.join(OUT, "web_model", "runway_model.json")
with open(model_path, "w") as f:
    json.dump(model_json, f, separators=(",", ":"), ensure_ascii=False)
model_kb = os.path.getsize(model_path) / 1024
gz_kb = len(zlib.compress(open(model_path, "rb").read(), 9)) / 1024
print(f"model json {model_kb:.0f} KB, about {gz_kb:.0f} KB compressed; {len(trees)} trees, {len(terms)} terms")

# %% [markdown]
# ### Parity vectors
# 200 synthetic profiles (random field values; descriptions assembled from vocabulary terms plus punctuation, emoji
# and mixed scripts) are scored here and shipped with the app, together with MinHash signatures for a few synthetic
# texts. `node tests/parity.test.mjs` fails if the JavaScript probabilities differ from these by more than 1e-6 or if
# any signature differs. No listing text from the dataset is exported.

# %%
rng = np.random.default_rng(SEED)
extra_tokens = ["!!", "RM50", "😊", "kucing-comel", "U.S.A", "3yo", "很可爱", "_x_", "ÉCOLE", "\n\t"]
parity_rows = []
for i in range(200):
    row = {c: int(rng.choice(df[c].values)) for c in CAT_FEATURES + NUM_FEATURES if c != "PhotoAmt"}
    row["PhotoAmt"] = float(rng.integers(0, 15))
    row["Name"] = "" if rng.random() < 0.15 else "Pet"
    words = list(rng.choice(terms, int(rng.integers(0, 40)))) + list(rng.choice(extra_tokens, int(rng.integers(0, 4))))
    rng.shuffle(words)
    row["Description"] = " ".join(words)
    parity_rows.append(row)
pdf = pd.DataFrame(parity_rows)
Xp = make_features(pdf)[BASE_FEATURES]
Xp[TEXT_FEATURE] = ridge_final.predict(vec_final.transform(pdf["Description"].values))
proba_p = booster_final.predict(Xp[FEATURES])
mh_texts = [" ".join(rng.choice(terms, int(n))) + " " + " ".join(rng.choice(extra_tokens, 3)) for n in [5, 20, 40, 80, 120]]
mh_texts += [mh_texts[-1] + " extra words appended here", "short text"]
minhash_vectors = [{"text": t, "sig": (lambda s: None if s is None else [int(v) for v in s])(minhash(t))} for t in mh_texts]
parity = {"inputs": parity_rows, "text_score": Xp[TEXT_FEATURE].round(10).tolist(), "proba": proba_p.round(10).tolist(),
          "minhash": minhash_vectors}
with open(os.path.join(OUT, "web_model", "parity.json"), "w") as f:
    json.dump(parity, f, ensure_ascii=False)

# %% [markdown]
# ## 13. Funds raised vs. operating cost per 1,000 active users
# The app has no paid API in the loop: inference runs in the visitor's browser, the site is static, and a small
# Cloudflare Worker stores campaigns and records sandbox payments. The behavioural inputs below are **documented
# synthetic assumptions** (ranges, not measurements) to be replaced by PetFinder.my's own conversion data in a pilot.
# A Monte Carlo run propagates the ranges.
#
# Pricing inputs (Cloudflare published pricing at the time of writing): Workers Free plan 100,000 requests/day;
# Workers Paid plan USD 5/month minimum, USD 0.30 per additional million requests; KV writes USD 5 per million and
# reads USD 0.50 per million beyond the included quota. The paid-plan figure below ignores included quotas, so it is
# an upper bound.

# %%
ASSUMPTIONS = {
    "supporters_per_1000": 900, "listers_per_1000": 100,
    "donor_conversion": (0.01, 0.02, 0.04), "avg_gift_rm": (15, 30, 60),
    "owner_share_of_listers": 0.5, "pro_conversion": (0.03, 0.08, 0.15), "pro_price_rm": (5, 6, 10),
    "payment_fee": (0.02, 0.03, 0.04), "fx_rm_per_usd": 4.3,
    "worker_calls_supporter": 4, "worker_calls_lister": 8, "kv_writes_per_donation": 3, "kv_writes_per_lister": 3,
}
A = ASSUMPTIONS
rs = np.random.default_rng(SEED)
N_SIM = 20000
tri = lambda t: rs.triangular(t[0], t[1], t[2], N_SIM)
donations = rs.binomial(A["supporters_per_1000"], tri(A["donor_conversion"]))
gross_don = donations * tri(A["avg_gift_rm"])
pro_buyers = rs.binomial(int(A["listers_per_1000"] * A["owner_share_of_listers"]), tri(A["pro_conversion"]))
gross_pro = pro_buyers * tri(A["pro_price_rm"])
net_rm = (gross_don + gross_pro) * (1 - tri(A["payment_fee"]))

calls = A["supporters_per_1000"] * A["worker_calls_supporter"] + A["listers_per_1000"] * A["worker_calls_lister"]
kv_writes = np.mean(donations + pro_buyers) * A["kv_writes_per_donation"] + A["listers_per_1000"] * A["kv_writes_per_lister"]
model_mb_per_1000 = gz_kb / 1024 * 1000


def monthly_cost_usd(mau):
    k = mau / 1000
    req, writes, reads = calls * k, kv_writes * k, calls * k
    free_ok = req / 30 < 100_000 and writes / 30 < 1_000 and reads / 30 < 100_000
    paid = 5 + req / 1e6 * 0.30 + writes / 1e6 * 5 + reads / 1e6 * 0.50
    return (0.0 if free_ok else None), paid


cost_rows = []
for mau in [1_000, 10_000, 100_000, 1_000_000]:
    free, paid = monthly_cost_usd(mau)
    cost_rows.append({"monthly active users": mau, "worker requests / month": int(calls * mau / 1000),
                      "free plan cost (USD)": "0" if free == 0 else "exceeds free plan",
                      "paid plan upper bound (USD)": round(paid, 2),
                      "paid cost per 1,000 users (USD)": round(paid / (mau / 1000), 4),
                      "model download (GB)": round(model_mb_per_1000 * mau / 1000 / 1024, 2)})
cost_df = pd.DataFrame(cost_rows)
display(cost_df)

net_usd = net_rm / A["fx_rm_per_usd"]
_, paid_1k = monthly_cost_usd(1000)
_, paid_100k = monthly_cost_usd(100_000)
sim = {
    "funds_p10_rm": float(np.percentile(net_rm, 10)), "funds_p50_rm": float(np.percentile(net_rm, 50)),
    "funds_p90_rm": float(np.percentile(net_rm, 90)), "funds_p50_usd": float(np.percentile(net_usd, 50)),
    "pro_share_of_funds": float(np.median(gross_pro / (gross_don + gross_pro + 1e-9))),
    "paid_cost_per_1000_at_1k_usd": float(paid_1k), "paid_cost_per_1000_at_100k_usd": float(paid_100k / 100),
    "funds_to_cost_ratio_at_100k": float(np.percentile(net_usd, 50) / (paid_100k / 100)),
    "worker_calls_per_1000": int(calls), "model_kb_gz": float(gz_kb),
}
print(json.dumps(sim, indent=2))
plt.figure(figsize=(6, 3.4))
plt.hist(net_rm, bins=60, color="#3b6e8f")
plt.title("Simulated net funds per 1,000 active users per month (RM)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figures", "funds_sim.png"), dpi=120)
plt.show()

# %% [markdown]
# ## 14. Metrics file and Writeup numbers
# All numbers quoted in the Writeup and on the app's "Model card" tab are read from `metrics.json`, written below.

# %%
dep = results["LightGBM (tabular + text) - deployed"]
metrics = {
    "eda": eda, "results": results, "leakage_random_cv": leak, "ablation_rescuer_volume": ablation,
    "segments": segment_df.to_dict("records"), "ece_100d": ece, "goal": goal_summary,
    "what_if": whatif_df.to_dict("records"), "pawpularity": paw_rows, "pawpularity_gain_pct": paw_gain_pct,
    "duplicates": {"threshold_table": threshold_df.to_dict("records"), "at_threshold": dup_stats},
    "simulation": sim, "assumptions": {k: list(v) if isinstance(v, tuple) else v for k, v in ASSUMPTIONS.items()},
    "cost_table": cost_df.to_dict("records"), "importance_top": importance_share.head(8).to_dict(),
    "n_trees": len(trees), "n_terms": len(terms), "n_rounds": n_rounds, "lightgbm": lgb.__version__,
}
with open(os.path.join(OUT, "web_model", "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=1, default=float)
print("written:", sorted(os.listdir(os.path.join(OUT, "web_model"))))

# %%
WRITEUP_TEMPLATE = r"""__WRITEUP_TEMPLATE__"""

prior_m = results["Prior (band frequencies)"]
logit_m = results["Logistic regression (tabular)"]
tab_m = results["LightGBM (tabular)"]
wi = {r["change"]: r for r in metrics["what_if"]}
seg_sorted = segment_df.sort_values("qwk")
weak, strong = seg_sorted.iloc[0], seg_sorted.iloc[-1]
seg_note = (f"Quality varies by segment: QWK is lowest for {weak['segment']} = {weak['value']} "
            f"({weak['qwk']:.3f}, n = {int(weak['n']):,}) and highest for {strong['segment']} = {strong['value']} "
            f"({strong['qwk']:.3f}, n = {int(strong['n']):,}); the Model card tab lists every segment.")
seg_nl = segment_df[(segment_df.segment == "description") & (segment_df.value == "mostly non-Latin")]
if len(seg_nl):
    seg_note += (f" Descriptions written mostly in non-Latin scripts (n = {int(seg_nl['n'].iloc[0]):,}) reach QWK "
                 f"{seg_nl['qwk'].iloc[0]:.3f}.")
n_cross, n_same = int(dup_stats["pairs_cross_rescuer"]), int(dup_stats["pairs_same_rescuer"])
if n_cross + n_same == 0:
    dup_note = "The starter data contains no pair above that threshold, so false holds on genuine listings should be rare."
else:
    dup_note = (f"In the starter data that threshold catches {n_cross:,} pairs from different rescuers "
                f"({100 * dup_stats['share_listings_flagged']:.1f}% of listings involved) and {n_same:,} pairs from "
                f"the same rescuer; reusing your own template is normal, so only the first kind is held.")
fill = {
    "n_listings": f"{eda['n_listings']:,}", "n_rescuers": f"{eda['n_rescuers']:,}",
    "top10_share": f"{100 * eda['top10_rescuer_share']:.0f}%", "share_100d": f"{100 * eda['share_no_adoption_100d']:.0f}%",
    "qwk": f"{dep['qwk_argmax']:.3f}", "ll": f"{dep['logloss']:.3f}",
    "mae": f"{dep['mae_days']:.1f}", "brier": f"{dep['brier_100d']:.3f}",
    "prior_ll": f"{prior_m['logloss']:.3f}", "prior_mae": f"{prior_m['mae_days']:.1f}",
    "logit_qwk": f"{logit_m['qwk_argmax']:.3f}", "logit_ll": f"{logit_m['logloss']:.3f}", "logit_mae": f"{logit_m['mae_days']:.1f}",
    "tab_qwk": f"{tab_m['qwk_argmax']:.3f}", "tab_ll": f"{tab_m['logloss']:.3f}", "tab_mae": f"{tab_m['mae_days']:.1f}",
    "leak_qwk": f"{leak['qwk_argmax']:.3f}", "leak_gap": f"{leak['qwk_argmax'] - dep['qwk_argmax']:+.3f}",
    "leak_note": ("That inflation is what grouped validation removes." if leak["qwk_argmax"] - dep["qwk_argmax"] > 0.005
                  else "The gap is small on this data, but grouped validation remains the honest default."),
    "abl_qwk": f"{ablation['qwk_argmax']:.3f}", "abl_gap": f"{ablation['qwk_argmax'] - dep['qwk_argmax']:+.3f}",
    "seg_note": seg_note, "dup_note": dup_note,
    "ece": f"{ece:.3f}",
    "prior_qwk": f"{prior_m['qwk_argmax']:.3f}",
    "photo_delta": f"{-wi.get('photos: 0-2 -> 5', {}).get('mean_days_saved', float('nan')):+.1f}",
    "video_delta": f"{-wi.get('add a video', {}).get('mean_days_saved', float('nan')):+.1f}",
    "vacc_delta": f"{-wi.get('vaccinated: no/unsure -> yes', {}).get('mean_days_saved', float('nan')):+.1f}",
    "paw_gain": f"{paw_gain_pct:.1f}% better" if paw_gain_pct > 0.05 else "no improvement", "paw_base": f"{paw_df.rmse.iloc[0]:.2f}", "paw_best": f"{paw_flag_best:.2f}",
    "paw_decision": ("That gain is too small to justify a photo score, so Runway does not ship one; photo advice comes "
                     "from the photo-count effect in the adoption model instead.") if paw_gain_pct < 2 else
                    ("That gain is large enough to be useful, so a composition checklist is a candidate for Runway Pro; "
                     "it is not shipped yet because the flags must be entered by hand."),
    "don_lo": f"{100 * A['donor_conversion'][0]:.0f}", "don_mid": f"{100 * A['donor_conversion'][1]:.0f}",
    "don_hi": f"{100 * A['donor_conversion'][2]:.0f}", "gift_lo": f"{A['avg_gift_rm'][0]}",
    "gift_mid": f"{A['avg_gift_rm'][1]}", "gift_hi": f"{A['avg_gift_rm'][2]}",
    "pro_conv": f"{100 * A['pro_conversion'][1]:.0f}", "pro_price": f"{A['pro_price_rm'][1]}",
    "fx": f"{A['fx_rm_per_usd']}",
    "goal_med": f"{goal_summary['median_goal_rm']:.0f}", "days_med": f"{goal_summary['median_expected_days']:.0f}",
    "f10": f"{sim['funds_p10_rm']:,.0f}", "f50": f"{sim['funds_p50_rm']:,.0f}", "f90": f"{sim['funds_p90_rm']:,.0f}",
    "f50_usd": f"{sim['funds_p50_usd']:,.0f}", "pro_share": f"{100 * sim['pro_share_of_funds']:.0f}%",
    "cost_1k": f"{sim['paid_cost_per_1000_at_1k_usd']:.2f}", "cost_100k": f"{sim['paid_cost_per_1000_at_100k_usd']:.3f}",
    "ratio_100k": f"{sim['funds_to_cost_ratio_at_100k']:,.0f}", "calls": f"{sim['worker_calls_per_1000']:,}",
    "model_kb": f"{sim['model_kb_gz']:.0f}", "n_trees": f"{len(trees):,}", "n_terms": f"{len(terms):,}",
}
writeup = WRITEUP_TEMPLATE
for k, v in fill.items():
    writeup = writeup.replace("{{" + k + "}}", v)
assert "{{" not in writeup, re.findall(r"\{\{\w+\}\}", writeup)
with open(os.path.join(OUT, "WRITEUP.md"), "w") as f:
    f.write(writeup)
body_words = len(writeup.split())
print("Writeup words:", body_words)
assert body_words <= 1500
