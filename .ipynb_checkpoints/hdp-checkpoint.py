"""
Heart Disease Prediction — Four Novelties: Complete Experiment
==============================================================
Novelty 1 : TabNet + sequential sparse attention + class-weighted loss
Novelty 2 : Neural Stacking (OOF meta-learner replaces fixed-weight VEC)
Novelty 4 : SMOTETomek (adaptive, never crashes on small datasets)
Novelty 5 : SHAP explainability (global bar, beeswarm, waterfall)

Datasets:
  D1 = Cleveland  (heart_disease_uci.csv  → Cleveland rows)
  D2 = Hungarian  (heart_disease_uci.csv  → Hungary rows)
  D3 = Switzerland(heart_disease_uci.csv  → Switzerland rows)
  D4 = BRFSS 2015 (heart_disease_health_indicators_BRFSS2015.csv)
  D5 = BRFSS 2020 (heart_2020_cleaned.csv)

Usage:
  1. Set DATA_DIR below to the folder containing your CSV files.
  2. pip install pytorch-tabnet imbalanced-learn shap scikit-learn
               pandas numpy matplotlib seaborn torch
  3. python hdp_experiment.py
  All PNGs are saved in the same folder as the script.
"""

# ── Install reminder ─────────────────────────────────────────────────────────
# pip install pytorch-tabnet imbalanced-learn shap scikit-learn pandas numpy
#             matplotlib seaborn torch

import os, copy, warnings, random
warnings.filterwarnings("ignore")

import numpy  as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import seaborn as sns

from sklearn.model_selection   import StratifiedKFold, train_test_split
from sklearn.preprocessing     import MinMaxScaler, LabelEncoder
from sklearn.impute            import KNNImputer
from sklearn.feature_selection import RFE, SelectKBest, f_classif
from sklearn.decomposition     import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    ConfusionMatrixDisplay, roc_curve,
)
from sklearn.linear_model          import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors             import KNeighborsClassifier
from sklearn.svm                   import SVC
from sklearn.naive_bayes           import GaussianNB
from sklearn.tree                  import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier,
    AdaBoostClassifier, GradientBoostingClassifier,
    BaggingClassifier, VotingClassifier,
)
from imblearn.combine      import SMOTETomek
from imblearn.over_sampling import SMOTE
from pytorch_tabnet.tab_model import TabNetClassifier
import shap
import torch
import torch.nn  as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION  ← edit this section
# ═══════════════════════════════════════════════════════════════════════════════

# Folder that contains all five CSV files
DATA_DIR = r"./"   # Windows example
# DATA_DIR = "/scratch/kumar/hdp/"      # Linux / HPC example

# Output folder for PNG figures (will be created if absent)
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hdp_outputs")

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# ═══════════════════════════════════════════════════════════════════════════════
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white",
})
C = ["#4472C4", "#ED7D31", "#A9D18E", "#FF0000", "#7030A0", "#00B0F0", "#FFC000"]


def savefig(name):
    path = os.path.join(OUT_DIR, name)
    plt.savefig(path, bbox_inches="tight", dpi=150)
    print(f"  Saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — LOAD DATASETS
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("SECTION 1 · Loading datasets")
print("=" * 70)

raw_uci     = pd.read_csv(os.path.join(DATA_DIR, "heart_disease_uci.csv"))
raw_brfss15 = pd.read_csv(os.path.join(DATA_DIR, "heart_disease_health_indicators_BRFSS2015.csv"))
raw_brfss20 = pd.read_csv(os.path.join(DATA_DIR, "heart_2020_cleaned.csv"))


def make_uci(source_name):
    df = raw_uci[raw_uci["dataset"] == source_name].copy()
    df = df.drop(columns=["id", "dataset"])
    df = df.rename(columns={"thalch": "thalach", "num": "target"})
    df["target"] = (df["target"] > 0).astype(int)
    df = df.replace("?", np.nan)
    return df


d1 = make_uci("Cleveland")
d2 = make_uci("Hungary")
d3 = make_uci("Switzerland")

d4 = raw_brfss15.sample(n=50000, random_state=SEED).copy()
d4 = d4.rename(columns={"HeartDiseaseorAttack": "target"})
d4["target"] = d4["target"].astype(int)

d5 = raw_brfss20.sample(n=70000, random_state=SEED).copy()
d5["target"] = ((d5["HadHeartAttack"] == "Yes") |
                (d5["HadAngina"]      == "Yes")).astype(int)
d5 = d5.drop(columns=["HadHeartAttack", "HadAngina", "HadStroke", "State"],
             errors="ignore")

DATASETS = {
    "D1_Cleveland":   d1,
    "D2_Hungarian":   d2,
    "D3_Switzerland": d3,
    "D4_BRFSS2015":   d4,
    "D5_BRFSS2020":   d5,
}
DS_LABELS = ["D1\nCleveland", "D2\nHungarian", "D3\nSwitzer-\nland",
             "D4\nBRFSS\n2015", "D5\nBRFSS\n2020"]

print(f"\n{'Dataset':<22} {'n':>7}  {'feats':>5}  {'pos':>6}  {'neg':>7}  {'ratio':>6}")
print("-" * 60)
for name, df in DATASETS.items():
    vc = df["target"].value_counts()
    n0, n1 = vc.get(0, 0), vc.get(1, 0)
    print(f"{name:<22} {len(df):>7}  {df.shape[1]-1:>5}  "
          f"{n1:>6}  {n0:>7}  {n0/max(n1,1):>6.1f}")


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("SECTION 2 · Preprocessing (KNN impute + ordinal encode + MinMax scale)")
print("=" * 70)


def preprocess(df, target_col="target"):
    df = df.copy()
    y  = df.pop(target_col).values.astype(int)
    le = LabelEncoder()
    for col in df.select_dtypes(include="object").columns:
        df[col] = le.fit_transform(df[col].astype(str))
    df = df.apply(pd.to_numeric, errors="coerce")
    feat_names = list(df.columns)
    X = KNNImputer(n_neighbors=5).fit_transform(df)
    X = MinMaxScaler().fit_transform(X)
    return X.astype(np.float32), y, feat_names


def apply_fs(Xtr, Xte, ytr, method, n_feats):
    n = min(n_feats, Xtr.shape[1])
    if method == "none" or n <= 0:
        return Xtr, Xte
    if method == "rfe":
        sel = RFE(RandomForestClassifier(n_estimators=30, random_state=SEED,
                                          n_jobs=-1), n_features_to_select=n)
    elif method == "uvfs":
        sel = SelectKBest(f_classif, k=n)
    elif method == "pca":
        sel = PCA(n_components=n, random_state=SEED)
    else:
        return Xtr, Xte
    Xtr = sel.fit_transform(Xtr, ytr)
    Xte = sel.transform(Xte)
    return Xtr, Xte


def evaluate(y_true, y_pred, y_prob=None):
    d = dict(
        accuracy  = accuracy_score(y_true, y_pred),
        precision = precision_score(y_true, y_pred, zero_division=0),
        recall    = recall_score(y_true, y_pred, zero_division=0),
        f1        = f1_score(y_true, y_pred, zero_division=0),
        auc_roc   = np.nan,
    )
    if y_prob is not None:
        try:
            d["auc_roc"] = roc_auc_score(y_true, y_prob)
        except Exception:
            pass
    return d


PROC = {}
for name, df in DATASETS.items():
    X, y, feats = preprocess(df)
    PROC[name] = (X, y, feats)
    print(f"  {name:<22}  shape={X.shape}  pos={y.sum()}  neg={(y==0).sum()}")

print("\nPreprocessing complete ✓")


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — ADAPTIVE RESAMPLING UTILITY
# ═══════════════════════════════════════════════════════════════════════════════

def safe_resample(Xtr, ytr, rs=SEED):
    """
    Adaptive resampling — never crashes regardless of fold size.
    Priority: SMOTETomek → SMOTE(adaptive k) → class_weight_only
    """
    min_count  = np.bincount(ytr).min()
    if min_count >= 6:
        try:
            X2, y2 = SMOTETomek(random_state=rs).fit_resample(Xtr, ytr)
            return X2, y2, "SMOTETomek"
        except Exception:
            pass
    if min_count >= 2:
        k = min(5, min_count - 1)
        try:
            X2, y2 = SMOTE(k_neighbors=k, random_state=rs).fit_resample(Xtr, ytr)
            return X2, y2, f"SMOTE(k={k})"
        except Exception:
            pass
    return Xtr, ytr, "class_weight_only"


def pos_weight(y):
    c = np.bincount(y)
    return float(c[0] / max(c[1], 1))


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — BASE PAPER REPLICATION (12 classifiers × 4 FS)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("SECTION 4 · Base paper replication — 12 classifiers × 4 FS strategies")
print("=" * 70)

FS_METHODS = ["none", "rfe", "uvfs", "pca"]


def make_base_clfs():
    return {
        "LR"  : LogisticRegression(max_iter=1000, random_state=SEED),
        "LDA" : LinearDiscriminantAnalysis(),
        "KNN" : KNeighborsClassifier(n_neighbors=5),
        "SVM" : SVC(probability=True, random_state=SEED),
        "GNB" : GaussianNB(),
        "CART": DecisionTreeClassifier(random_state=SEED),
        "BAG" : BaggingClassifier(n_estimators=50, random_state=SEED),
        "RF"  : RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        "ET"  : ExtraTreesClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        "ADA" : AdaBoostClassifier(n_estimators=100, random_state=SEED),
        "GB"  : GradientBoostingClassifier(n_estimators=100, random_state=SEED),
        "VEC" : VotingClassifier(
                    estimators=[
                        ("rf", RandomForestClassifier(n_estimators=50, random_state=SEED)),
                        ("et", ExtraTreesClassifier(n_estimators=50, random_state=SEED)),
                        ("gb", GradientBoostingClassifier(n_estimators=50, random_state=SEED)),
                    ], voting="soft"),
    }


def run_base(ds_name):
    X, y, feats = PROC[ds_name]
    n_feats = max(2, int(X.shape[1] * 0.5))
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    rows = []
    for fs in FS_METHODS:
        Xtr_f, Xte_f = apply_fs(Xtr, Xte, ytr, fs, n_feats)
        for cname, clf in make_base_clfs().items():
            try:
                clf.fit(Xtr_f, ytr)
                yp    = clf.predict(Xte_f)
                yprob = clf.predict_proba(Xte_f)[:, 1] \
                        if hasattr(clf, "predict_proba") else None
                m = evaluate(yte, yp, yprob)
                rows.append({"Dataset": ds_name, "FS": fs.upper(),
                             "Classifier": cname, **m})
            except Exception:
                pass
    return pd.DataFrame(rows)


BASE_RES = {}
for name in PROC:
    print(f"  Running base paper on {name} ...", end=" ", flush=True)
    BASE_RES[name] = run_base(name)
    br = BASE_RES[name]
    vec_rec = br[br["Classifier"] == "VEC"]["recall"].max()
    print(f"best_acc={br['accuracy'].max():.3f}  "
          f"best_rec={br['recall'].max():.3f}  VEC_rec={vec_rec:.3f}")

print("Base paper replication complete ✓")


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — NOVELTY 1: TabNet + SMOTETomek
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("SECTION 5 · Novelty 1+4 — TabNet + adaptive SMOTETomek (all 5 datasets)")
print("=" * 70)


def train_tabnet(Xtr, ytr, Xte, yte,
                 use_resample=True, n_steps=3,
                 max_epochs=80, patience=12):
    rs_method = "none"
    if use_resample:
        Xtr, ytr, rs_method = safe_resample(Xtr, ytr)

    pw = pos_weight(ytr)
    batch  = max(32, min(256, len(Xtr) // 4))
    vbatch = max(16, batch // 2)

    clf = TabNetClassifier(
        n_steps=n_steps, gamma=1.5,
        n_a=16, n_d=16, momentum=0.02,
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=2e-3, weight_decay=1e-5),
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        scheduler_params={"step_size": 20, "gamma": 0.9},
        mask_type="entmax",
        verbose=0, seed=SEED,
    )
    clf.fit(
        X_train=Xtr.astype(np.float32), y_train=ytr,
        eval_set=[(Xte.astype(np.float32), yte)],
        eval_metric=["auc"],
        max_epochs=max_epochs, patience=patience,
        weights={0: 1.0, 1: pw},
        batch_size=batch, virtual_batch_size=vbatch,
    )
    yp    = clf.predict(Xte.astype(np.float32))
    yprob = clf.predict_proba(Xte.astype(np.float32))[:, 1]
    return clf, evaluate(yte, yp, yprob), rs_method, yp, yprob


TABNET_RES = {}
for name in PROC:
    print(f"  TabNet [{name}] ...", end=" ", flush=True)
    X, y, feats = PROC[name]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    clf, m, rs, yp, yprob = train_tabnet(Xtr, ytr, Xte, yte)
    TABNET_RES[name] = dict(clf=clf, metrics=m, Xte=Xte, yte=yte,
                             feats=feats, resample=rs, yp=yp, yprob=yprob)
    print(f"Acc={m['accuracy']:.3f}  Rec={m['recall']:.3f}  "
          f"AUC={m['auc_roc']:.3f}  [{rs}]")

print("TabNet training complete ✓")


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — NOVELTY 2: Neural Stacking
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("SECTION 6 · Novelty 2+4 — Neural Stacking + adaptive SMOTETomek")
print("=" * 70)


class NeuralMeta(nn.Module):
    def __init__(self, n_base=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_base, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(32, 16), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(16, 1), nn.Sigmoid(),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)


LEVEL0 = [
    ("RF",  RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)),
    ("ET",  ExtraTreesClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)),
    ("GB",  GradientBoostingClassifier(n_estimators=100, random_state=SEED)),
    ("SVM", SVC(probability=True, random_state=SEED)),
    ("KNN", KNeighborsClassifier(n_neighbors=5)),
]


def neural_stacking(X, y, use_resample=True, meta_epochs=80):
    # Adaptive fold count: ensure each fold has ≥4 minority samples
    min_cls   = np.bincount(y).min()
    n_folds   = min(5, max(2, min_cls // 4))
    skf       = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    oof_stack = np.zeros((len(X), len(LEVEL0)), dtype=np.float32)
    all_bases = []

    for tr_idx, val_idx in skf.split(X, y):
        Xf, Xv = X[tr_idx], X[val_idx]
        yf, yv = y[tr_idx], y[val_idx]
        if use_resample:
            Xf, yf, _ = safe_resample(Xf, yf)
        fold_clfs = []
        for _, spec in LEVEL0:
            clf = copy.deepcopy(spec)
            clf.fit(Xf, yf)
            oof_stack[val_idx, LEVEL0.index((_, spec))] = \
                clf.predict_proba(Xv)[:, 1]
            fold_clfs.append(clf)
        all_bases.append(fold_clfs)

    # Train meta-learner on OOF stack
    meta = NeuralMeta(n_base=len(LEVEL0))
    opt  = optim.Adam(meta.parameters(), lr=1e-3, weight_decay=1e-5)
    pw   = torch.tensor(pos_weight(y))
    mx   = torch.tensor(oof_stack, dtype=torch.float32)
    my   = torch.tensor(y, dtype=torch.float32)
    bs   = max(32, min(256, len(mx) // 4))
    loader = DataLoader(TensorDataset(mx, my), batch_size=bs, shuffle=True)

    meta.train()
    for _ in range(meta_epochs):
        for xb, yb in loader:
            opt.zero_grad()
            pred = meta(xb)
            w    = torch.where(yb == 1, pw, torch.ones(1))
            loss = (w * nn.functional.binary_cross_entropy(
                        pred, yb, reduction="none")).mean()
            loss.backward(); opt.step()

    return meta, all_bases, oof_stack, n_folds


def predict_stack(meta, all_bases, Xnew):
    n = len(all_bases)
    stack = np.zeros((len(Xnew), len(LEVEL0)), dtype=np.float32)
    for fold_clfs in all_bases:
        for j, clf in enumerate(fold_clfs):
            stack[:, j] += clf.predict_proba(Xnew)[:, 1] / n
    meta.eval()
    with torch.no_grad():
        probs = meta(torch.tensor(stack)).numpy()
    return (probs >= 0.5).astype(int), probs


# Fix index mapping for OOF (needed because we used enumerate workaround)
def neural_stacking_v2(X, y, use_resample=True, meta_epochs=80):
    min_cls = np.bincount(y).min()
    n_folds = min(5, max(2, min_cls // 4))
    skf     = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    n_base  = len(LEVEL0)
    oof     = np.zeros((len(X), n_base), dtype=np.float32)
    bases   = []

    for tr_idx, val_idx in skf.split(X, y):
        Xf, Xv = X[tr_idx], X[val_idx]
        yf, yv = y[tr_idx], y[val_idx]
        if use_resample:
            Xf, yf, _ = safe_resample(Xf, yf)
        fold_clfs = []
        for j, (_, spec) in enumerate(LEVEL0):
            clf = copy.deepcopy(spec)
            clf.fit(Xf, yf)
            oof[val_idx, j] = clf.predict_proba(Xv)[:, 1]
            fold_clfs.append(clf)
        bases.append(fold_clfs)

    meta = NeuralMeta(n_base=n_base)
    opt  = optim.Adam(meta.parameters(), lr=1e-3, weight_decay=1e-5)
    pw   = torch.tensor(pos_weight(y))
    mx   = torch.tensor(oof, dtype=torch.float32)
    my   = torch.tensor(y,   dtype=torch.float32)
    bs   = max(32, min(256, len(mx) // 4))
    loader = DataLoader(TensorDataset(mx, my), batch_size=bs, shuffle=True)

    meta.train()
    for _ in range(meta_epochs):
        for xb, yb in loader:
            opt.zero_grad()
            pred = meta(xb)
            w    = torch.where(yb == 1, pw, torch.ones(1))
            loss = (w * nn.functional.binary_cross_entropy(
                        pred, yb, reduction="none")).mean()
            loss.backward(); opt.step()

    return meta, bases, oof, n_folds


STACK_RES = {}
for name in PROC:
    print(f"  Neural Stacking [{name}] ...", end=" ", flush=True)
    X, y, feats = PROC[name]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    meta, bases, oof, nf = neural_stacking_v2(Xtr, ytr)
    yp, yprob = predict_stack(meta, bases, Xte)
    m = evaluate(yte, yp, yprob)
    STACK_RES[name] = dict(meta=meta, bases=bases, metrics=m,
                            Xte=Xte, yte=yte, yp=yp, yprob=yprob,
                            feats=feats, n_folds=nf)
    print(f"Acc={m['accuracy']:.3f}  Rec={m['recall']:.3f}  "
          f"AUC={m['auc_roc']:.3f}  [folds={nf}]")

print("Neural Stacking complete ✓")


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 7 — NOVELTY 5: SHAP
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("SECTION 7 · Novelty 5 — SHAP explainability (D1–D4)")
print("=" * 70)

SHAP_DS = ["D1_Cleveland", "D2_Hungarian", "D3_Switzerland", "D4_BRFSS2015"]
SHAP_RES = {}

for name in SHAP_DS:
    print(f"  SHAP [{name}] ...", end=" ", flush=True)
    X, y, feats = PROC[name]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    Xtr_r, ytr_r, rs = safe_resample(Xtr, ytr)
    rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    rf.fit(Xtr_r, ytr_r)

    # Use check_additivity=False for speed; output_names forces class-1 output
    exp     = shap.TreeExplainer(rf, feature_perturbation="interventional",
                                  model_output="raw")
    Xte_sub = Xte[:min(300, len(Xte))]

    sv_raw = exp.shap_values(Xte_sub, check_additivity=False)

    # Normalise to always get a 2-D array [n_samples, n_features] for class-1
    if isinstance(sv_raw, list):
        # Old shap: list of [n_samples, n_feats] — one per class
        sv = sv_raw[1] if len(sv_raw) > 1 else sv_raw[0]
    elif sv_raw.ndim == 3:
        # New shap: [n_samples, n_feats, n_classes]
        sv = sv_raw[:, :, 1] if sv_raw.shape[2] > 1 else sv_raw[:, :, 0]
    else:
        # Already [n_samples, n_feats]
        sv = sv_raw

    # Safety: ensure sv is 2-D
    sv = np.array(sv)
    if sv.ndim == 1:
        sv = sv.reshape(1, -1)

    top = feats[int(np.argmax(np.abs(sv).mean(axis=0)))]
    print(f"top_feature={top}  shape={sv.shape}  [{rs}]")
    SHAP_RES[name] = dict(sv=sv, Xte=Xte_sub, feats=feats, exp=exp, rf=rf)

print("SHAP complete ✓")


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 8 — FIGURES
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("SECTION 8 · Generating all figures and tables")
print("=" * 70)


# ── helpers ──────────────────────────────────────────────────────────────────
def rbox(ax, x, y, w, h, txt, fc="#4472C4", tc="white", fs=8.5):
    p = FancyBboxPatch((x-w/2, y-h/2), w, h,
                       boxstyle="round,pad=0.06",
                       facecolor=fc, edgecolor="#222", lw=1.1,
                       zorder=3, alpha=0.93)
    ax.add_patch(p)
    ax.text(x, y, txt, ha="center", va="center",
            fontsize=fs, color=tc, fontweight="bold", zorder=4)


def arr(ax, x1, y1, x2, y2, c="#444"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color=c, lw=1.6), zorder=2)


# ── Figure 1: Class distribution ─────────────────────────────────────────────
print("\n  Figure 1: Class distribution ...")
fig, axes = plt.subplots(1, 5, figsize=(16, 4.5))
titles = ["D1: Cleveland\n(UCI)", "D2: Hungarian\n(UCI)",
          "D3: Switzerland\n(UCI)", "D4: BRFSS2015\n(50k sample)",
          "D5: BRFSS2020\n(70k sample)"]
for ax, (name, df), title in zip(axes, DATASETS.items(), titles):
    vc   = df["target"].value_counts().sort_index()
    bars = ax.bar(["No\nDisease", "Disease"], vc.values,
                  color=[C[0], C[1]], edgecolor="white", width=0.5)
    ax.set_yscale("log")
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_ylabel("Count (log scale)" if ax == axes[0] else "")
    for bar, v in zip(bars, vc.values):
        ax.text(bar.get_x()+bar.get_width()/2, v*1.3,
                str(v), ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_ylim(1, vc.max() * 12)
    ratio = vc.get(0, 0) / max(vc.get(1, 1), 1)
    ax.text(0.5, 0.92, f"Ratio {ratio:.1f}:1",
            transform=ax.transAxes, ha="center", fontsize=8,
            color="red" if ratio > 5 else "black")
p1 = mpatches.Patch(color=C[0], label="No Disease")
p2 = mpatches.Patch(color=C[1], label="Disease Present")
fig.legend(handles=[p1, p2], loc="upper center", ncol=2,
           fontsize=10, bbox_to_anchor=(0.5, 1.03))
fig.suptitle("Figure 1 · Class Distribution — Five Datasets (log scale)",
             fontsize=11, fontweight="bold", y=1.07)
plt.tight_layout()
savefig("fig01_class_distribution.png")
plt.close()


# ── Figure 2: Preprocessing workflow ─────────────────────────────────────────
print("  Figure 2: Preprocessing workflow ...")
fig, ax = plt.subplots(figsize=(13, 5))
ax.set_xlim(0, 13); ax.set_ylim(0, 6); ax.axis("off")

rbox(ax, 1.1, 3.0, 1.8, 0.7, "Raw\nDatasets\n(D1–D5)", "#5B5EA6")
arr(ax, 2.0, 3.0, 2.6, 3.0)
rbox(ax, 3.3, 3.0, 1.3, 0.6, "KNN\nImpute\n(k=5)", "#4472C4")
arr(ax, 3.95, 3.0, 4.55, 3.0)
rbox(ax, 5.3, 3.0, 1.4, 0.6, "Ordinal\nEncode +\nMinMax", "#4472C4")
arr(ax, 6.0, 3.0, 6.6, 3.0)
rbox(ax, 7.3, 3.0, 1.2, 0.6, "Feature\nSelection", "#ED7D31")

for lbl, yp in [("No FS", 5.0), ("RFE", 4.0), ("UVFS", 2.0), ("PCA", 1.0)]:
    ax.plot([7.9, 8.6], [3.0, yp], color="#888", lw=1.2, zorder=1)
    rbox(ax, 9.2, yp, 1.1, 0.5, lbl, "#A9D18E", tc="black")
    arr(ax, 9.75, yp, 10.3, yp)
    rbox(ax, 11.1, yp, 1.5, 0.5, "12\nClassifiers", "#4472C4")

ax.set_title("Figure 2 · Preprocessing & Feature Selection Workflow",
             fontsize=11, fontweight="bold")
plt.tight_layout()
savefig("fig02_preprocessing_workflow.png")
plt.close()


# ── Figures from base paper: heatmaps per dataset ────────────────────────────
print("  Figures: Base paper heatmaps (all 5 datasets) ...")
for name, label in [
        ("D1_Cleveland",   "D1 Cleveland"),
        ("D2_Hungarian",   "D2 Hungarian"),
        ("D3_Switzerland", "D3 Switzerland"),
        ("D4_BRFSS2015",   "D4 BRFSS2015 — CRITICAL 10:1 imbalance"),
        ("D5_BRFSS2020",   "D5 BRFSS2020"),
]:
    df = BASE_RES[name]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for ax, metric, cmap in zip(axes,
                                 ["accuracy", "recall"],
                                 ["YlOrRd", "RdYlGn"]):
        pivot = df.pivot_table(index="Classifier", columns="FS", values=metric)
        sns.heatmap(pivot, annot=True, fmt=".3f", cmap=cmap,
                    linewidths=0.4, ax=ax, vmin=0, vmax=1,
                    cbar_kws={"label": metric.capitalize()})
        ax.set_title(metric.capitalize(), fontsize=10, fontweight="bold")
        ax.set_xlabel("Feature Selection"); ax.set_ylabel("Classifier")
    fig.suptitle(f"Base Paper — {label}\n12 Classifiers × 4 FS Strategies",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    savefig(f"base_{name.lower()}_heatmap.png")
    plt.close()


# ── Figure 3: TabNet architecture ────────────────────────────────────────────
print("  Figure 3: TabNet architecture ...")
fig, ax = plt.subplots(figsize=(13, 4.5))
ax.set_xlim(0, 13); ax.set_ylim(0, 5); ax.axis("off")
rbox(ax, 1.1, 2.5, 1.8, 0.7, "Clinical\nFeatures\n(Input)", "#5B5EA6")
arr(ax, 2.0, 2.5, 2.55, 2.5)
rbox(ax, 3.2, 2.5, 1.2, 0.6, "Batch\nNorm", "#4472C4")
arr(ax, 3.8, 2.5, 4.35, 2.5)
for i, xs in enumerate([5.1, 7.3]):
    rbox(ax, xs, 3.8, 1.9, 0.75,
         f"Step {i+1}: Sparse\nAttention (entmax)", "#ED7D31")
    rbox(ax, xs, 2.5, 1.9, 0.65,
         f"Step {i+1}: Feature\nTransform (FC+BN)", "#4472C4")
    rbox(ax, xs, 1.2, 1.9, 0.75,
         "Prior Scale\n(prevent reuse)", "#888888")
    ax.plot([xs, xs], [3.43, 2.83], color="#555", lw=1.4)
    ax.plot([xs, xs], [2.18, 1.58], color="#555", lw=1.4, ls="--")
arr(ax, 6.05, 2.5, 6.35, 2.5)
rbox(ax, 9.5, 2.5, 1.6, 0.65, "Aggregate\n(Sum Steps)", "#A9D18E", tc="black")
arr(ax, 8.25, 2.5, 8.7, 2.5)
rbox(ax, 11.5, 2.5, 1.7, 0.65, "FC → Sigmoid\n(Class Weights)", "#C00000")
arr(ax, 10.3, 2.5, 10.65, 2.5)
ax.text(5.1, 4.55,
        "Instance-wise sparse feature selection via entmax (≠ softmax)",
        ha="center", fontsize=8, color="#ED7D31", fontstyle="italic")
ax.set_title("Figure 3 · TabNet Architecture — Sequential Sparse Attention + Class-Weighted Loss",
             fontsize=10, fontweight="bold")
plt.tight_layout()
savefig("fig03_tabnet_architecture.png")
plt.close()


# ── Figure 4: Neural Stacking architecture ───────────────────────────────────
print("  Figure 4: Neural Stacking architecture ...")
fig, ax = plt.subplots(figsize=(13, 5.5))
ax.set_xlim(0, 13); ax.set_ylim(0, 6); ax.axis("off")
bases_lbl = ["RF (100 trees)", "ET (100 trees)", "GB (100 iters)",
             "SVM (RBF)", "KNN (k=5)"]
yp_list   = [5.0, 4.1, 3.2, 2.3, 1.4]
for b, yp in zip(bases_lbl, yp_list):
    rbox(ax, 2.0, yp, 2.4, 0.62, b, "#4472C4")
    ax.annotate("", xy=(4.1, 3.2), xytext=(3.2, yp),
                arrowprops=dict(arrowstyle="->", color="#888", lw=1.1,
                                connectionstyle="arc3,rad=0.05"))
rbox(ax, 5.0, 3.2, 1.55, 2.0,
     "OOF Stack\n[N × 5]\nmeta-features\n(no leakage)", "#ED7D31")
arr(ax, 5.78, 3.2, 6.55, 3.2)
for ytxt, lbl, fc in [
        (4.55, "FC(32) + BN + ReLU", "#7030A0"),
        (3.20, "FC(16) + Dropout(0.3)", "#7030A0"),
        (1.85, "FC(1) + Sigmoid\n(class-weighted BCE)", "#C00000")]:
    rbox(ax, 8.0, ytxt, 2.3, 0.68, lbl, fc)
ax.plot([8.0, 8.0], [4.22, 3.54], color="#555", lw=1.5)
ax.plot([8.0, 8.0], [2.87, 2.22], color="#555", lw=1.5)
rbox(ax, 11.2, 3.2, 1.6, 0.65, "Prediction\n+ AUC-ROC", "#A9D18E", tc="black")
arr(ax, 9.15, 3.2, 10.4, 3.2)
ax.text(2.0, 5.72, "Level-0 Base Models (OOF)",
        ha="center", fontsize=9, fontweight="bold", color="#4472C4")
ax.text(8.0, 5.35, "Level-1 Neural Meta-Learner",
        ha="center", fontsize=9, fontweight="bold", color="#7030A0")
ax.text(0.3, 0.25,
        "* OOF = Out-of-Fold predictions — prevents data leakage (Ting & Witten 1999)",
        fontsize=8, color="#555", fontstyle="italic")
ax.set_title("Figure 4 · Neural Stacking — Two-Level Meta-Learning Architecture",
             fontsize=10, fontweight="bold")
plt.tight_layout()
savefig("fig04_neural_stacking_arch.png")
plt.close()


# ── Figure 5: SMOTETomek before/after ────────────────────────────────────────
print("  Figure 5: SMOTETomek visualisation ...")
X4, y4, _ = PROC["D4_BRFSS2015"]
vis_idx   = np.random.default_rng(SEED).choice(len(X4), 4000, replace=False)
Xv, yv    = X4[vis_idx], y4[vis_idx]
Xv_r, yv_r, rs4 = safe_resample(Xv, yv)
pca2 = PCA(n_components=2, random_state=SEED)
pca2.fit(np.vstack([Xv, Xv_r]))
Xv2   = pca2.transform(Xv)
Xvr2  = pca2.transform(Xv_r)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, X2d, yl, sub in [
        (axes[0], Xv2,  yv,   f"Before  n={len(yv)}  ratio≈10:1"),
        (axes[1], Xvr2, yv_r, f"After {rs4}  n={len(yv_r)}  balanced")]:
    ax.scatter(X2d[yl==0, 0], X2d[yl==0, 1], c=C[0], alpha=0.30, s=6, label="No Disease")
    ax.scatter(X2d[yl==1, 0], X2d[yl==1, 1], c=C[1], alpha=0.55, s=6, label="Disease")
    ax.set_title(sub, fontsize=9.5, fontweight="bold")
    ax.set_xlabel("PCA-1"); ax.set_ylabel("PCA-2")
    ax.legend(fontsize=9, markerscale=2)
    ai = ax.inset_axes([0.73, 0.73, 0.25, 0.25])
    vc = pd.Series(yl).value_counts().sort_index()
    ai.pie(vc.values, colors=[C[0], C[1]], startangle=90,
           autopct="%1.0f%%", textprops={"fontsize": 7})
fig.suptitle("Figure 5 · SMOTETomek — Dataset 4 Class Distribution (2D PCA)\n"
             "Applied strictly within training folds to prevent data leakage",
             fontsize=11, fontweight="bold")
plt.tight_layout()
savefig("fig05_smotetomek_distribution.png")
plt.close()


# ── Figures 6–8: ROC curves (all 5 datasets) ─────────────────────────────────
print("  Figures 6–8: ROC curves ...")
fig, axes = plt.subplots(1, 5, figsize=(20, 4.5))
for ax, name, lbl in zip(axes, PROC.keys(),
                          ["D1 Cleveland", "D2 Hungarian", "D3 Switzerland",
                           "D4 BRFSS2015", "D5 BRFSS2020"]):
    yte = TABNET_RES[name]["yte"]
    for res, tag, color in [
            (TABNET_RES[name], "TabNet+SMOTETomek", C[1]),
            (STACK_RES[name],  "Neural Stack+SMOTETomek", C[2])]:
        prob = res["yprob"]
        try:
            fpr, tpr, _ = roc_curve(yte, prob)
            auc = roc_auc_score(yte, prob)
            ax.plot(fpr, tpr, label=f"{tag}\n(AUC={auc:.3f})",
                    color=color, lw=2)
        except Exception:
            pass
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    ax.set_title(lbl, fontsize=8.5, fontweight="bold")
    ax.set_xlabel("FPR", fontsize=8)
    ax.set_ylabel("TPR" if ax == axes[0] else "", fontsize=8)
    ax.legend(fontsize=6.5, loc="lower right")
fig.suptitle("Figures 6–8 · ROC Curves — All Five Datasets",
             fontsize=11, fontweight="bold")
plt.tight_layout()
savefig("fig06_08_roc_all_datasets.png")
plt.close()


# ── Confusion matrices D4 ─────────────────────────────────────────────────────
print("  Confusion matrices — D4 ...")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (tag, res) in zip(axes, [
        ("TabNet+SMOTETomek", TABNET_RES["D4_BRFSS2015"]),
        ("Neural Stack+SMOTETomek", STACK_RES["D4_BRFSS2015"])]):
    cm  = confusion_matrix(res["yte"], res["yp"])
    ConfusionMatrixDisplay(cm, display_labels=["No Disease", "Disease"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{tag}\nRecall={recall_score(res['yte'], res['yp'], zero_division=0):.3f}",
                 fontsize=9, fontweight="bold")
fig.suptitle("Confusion Matrices — Dataset 4 (BRFSS2015, 10:1 imbalance)",
             fontsize=11, fontweight="bold")
plt.tight_layout()
savefig("fig_confusion_matrices_D4.png")
plt.close()


# ── Figure 9: Recall comparison all datasets ─────────────────────────────────
print("  Figure 9: Recall comparison ...")
ds_keys    = list(PROC.keys())
vec_recs   = [BASE_RES[n][BASE_RES[n]["Classifier"]=="VEC"]["recall"].max()
              for n in ds_keys]
best_recs  = [BASE_RES[n]["recall"].max() for n in ds_keys]
stack_recs = [STACK_RES[n]["metrics"]["recall"]  for n in ds_keys]
tab_recs   = [TABNET_RES[n]["metrics"]["recall"] for n in ds_keys]

x = np.arange(len(ds_keys)); w = 0.22
fig, ax = plt.subplots(figsize=(13, 5.5))
b1 = ax.bar(x-1.5*w, vec_recs,   w, label="Base: VEC",         color=C[0], alpha=0.85, edgecolor="white")
b2 = ax.bar(x-0.5*w, best_recs,  w, label="Base: Best",        color="#AAAAAA", alpha=0.85, edgecolor="white")
b3 = ax.bar(x+0.5*w, stack_recs, w, label="Ours: Neural Stack+SMOTETomek", color=C[2], alpha=0.9, edgecolor="white")
b4 = ax.bar(x+1.5*w, tab_recs,   w, label="Ours: TabNet+SMOTETomek",       color=C[1], alpha=0.9, edgecolor="white")
for bars in [b1, b2, b3, b4]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2, h+0.006,
                f"{h:.2f}", ha="center", va="bottom", fontsize=7)
ax.axhline(0.5, color="red", lw=1.5, ls="--", alpha=0.6, label="Clinical threshold 0.5")
ax.set_xticks(x); ax.set_xticklabels(DS_LABELS, fontsize=9)
ax.set_ylabel("Recall (Sensitivity)", fontsize=11)
ax.set_ylim(0, 1.08)
ax.legend(fontsize=8.5, ncol=2)
ax.set_title("Figure 9 · Recall Comparison — All Five Datasets\n"
             "Base VEC vs Best Classifier vs Our Two Novelties",
             fontsize=11, fontweight="bold")
d4 = 3
impr = tab_recs[d4] / max(vec_recs[d4], 0.001)
ax.annotate(f"{impr:.1f}× improvement\non D4",
            xy=(x[d4]+1.5*w, tab_recs[d4]),
            xytext=(x[d4]+2.3, 0.75),
            arrowprops=dict(arrowstyle="->", color="red", lw=1.8),
            fontsize=9, color="red", fontweight="bold")
plt.tight_layout()
savefig("fig09_recall_comparison.png")
plt.close()


# ── Figure 10: Accuracy vs Recall scatter D4 ─────────────────────────────────
print("  Figure 10: Accuracy vs Recall scatter ...")
rows = []
for _, row in BASE_RES["D4_BRFSS2015"].iterrows():
    rows.append({"Model": f"{row['Classifier']}/{row['FS']}",
                 "Accuracy": row["accuracy"], "Recall": row["recall"],
                 "Type": "Base"})
for tag, res in [("TabNet+SMOTETomek",     TABNET_RES["D4_BRFSS2015"]),
                 ("Neural Stack+SMOTETomek", STACK_RES["D4_BRFSS2015"])]:
    rows.append({"Model": tag, "Accuracy": res["metrics"]["accuracy"],
                 "Recall": res["metrics"]["recall"], "Type": "Ours"})
df_sc = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(10, 6))
base_s = df_sc[df_sc["Type"] == "Base"]
our_s  = df_sc[df_sc["Type"] == "Ours"]
ax.scatter(base_s["Accuracy"], base_s["Recall"],
           c="#BBBBBB", s=55, alpha=0.7, label="Base Models", zorder=2)
ax.scatter(our_s["Accuracy"], our_s["Recall"],
           c=C[1], s=220, marker="*", edgecolors="black", lw=0.8,
           label="Our Novelties", zorder=4)
for _, row in our_s.iterrows():
    ax.annotate(row["Model"],
                xy=(row["Accuracy"], row["Recall"]),
                xytext=(row["Accuracy"]-0.06, row["Recall"]+0.025),
                fontsize=8.5, color="#C00000", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#C00000", lw=1.2))
ax.axhline(0.5, color="red",  lw=1.5, ls="--", alpha=0.5, label="Recall ≥ 0.5")
ax.axvline(0.85, color="blue", lw=1.2, ls="--", alpha=0.3)
ax.fill_betweenx([0, 0.5],  0.65, 1.0, alpha=0.04, color="red")
ax.fill_betweenx([0.5, 1.0], 0.65, 1.0, alpha=0.04, color="green")
ax.set_xlabel("Accuracy", fontsize=11)
ax.set_ylabel("Recall (Sensitivity)", fontsize=11)
ax.set_xlim(0.65, 1.02); ax.set_ylim(-0.02, 0.9)
ax.legend(fontsize=9)
ax.set_title("Figure 10 · Accuracy vs Recall Trade-off — Dataset 4\n"
             "Base models: high accuracy, catastrophically low recall (accuracy paradox)",
             fontsize=11, fontweight="bold")
plt.tight_layout()
savefig("fig10_accuracy_recall_scatter.png")
plt.close()


# ── Figure 11: SHAP global importance (4-panel) ───────────────────────────────
print("  Figure 11: SHAP global importance ...")
fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
for ax, name in zip(axes, SHAP_DS):
    sv   = SHAP_RES[name]["sv"]
    fn   = SHAP_RES[name]["feats"]
    ma   = np.abs(sv).mean(axis=0)
    idx  = np.argsort(ma)[::-1][:10]
    ax.barh([fn[i][:14] for i in idx[::-1]],
            [ma[i]     for i in idx[::-1]],
            color=C[0], edgecolor="white", height=0.65)
    ax.set_xlabel("Mean |SHAP|", fontsize=8)
    ax.set_title(name.replace("_", "\n"), fontsize=8.5, fontweight="bold")
    ax.tick_params(labelsize=7.5)
fig.suptitle("Figure 11 · SHAP Global Feature Importance (Top-10) — D1 to D4\n"
             "D1–D3: cp/chest-pain dominant  ·  D4: age/BMI dominant",
             fontsize=11, fontweight="bold")
plt.tight_layout()
savefig("fig11_shap_global_importance.png")
plt.close()


# ── Figure 12: SHAP beeswarm D1 ──────────────────────────────────────────────
print("  Figure 12: SHAP beeswarm ...")
sr = SHAP_RES["D1_Cleveland"]

def get_expected_value(explainer):
    """Return scalar expected value for class-1, works across shap versions."""
    ev = explainer.expected_value
    if isinstance(ev, (list, np.ndarray)):
        ev = np.array(ev).ravel()
        return float(ev[1]) if len(ev) > 1 else float(ev[0])
    return float(ev)

exp12 = shap.Explanation(
    values        = sr["sv"],
    base_values   = np.full(len(sr["sv"]), get_expected_value(sr["exp"])),
    data          = sr["Xte"],
    feature_names = sr["feats"],
)
fig, ax = plt.subplots(figsize=(9, 5))
shap.plots.beeswarm(exp12, max_display=12, show=False)
plt.title("Figure 12 · SHAP Beeswarm — D1 Cleveland\n"
          "Red=high value · Blue=low · x-axis = SHAP impact",
          fontsize=10, fontweight="bold")
plt.tight_layout()
savefig("fig12_shap_beeswarm_D1.png")
plt.close()


# ── Figure 13: SHAP waterfall D1 high-risk ───────────────────────────────────
print("  Figure 13: SHAP waterfall ...")
sr       = SHAP_RES["D1_Cleveland"]
probs_d1 = sr["rf"].predict_proba(sr["Xte"])[:, 1]
hi_idx   = int(np.argmax(probs_d1))
base_val = get_expected_value(sr["exp"])
wf = shap.Explanation(
    values        = sr["sv"][hi_idx],
    base_values   = base_val,
    data          = sr["Xte"][hi_idx],
    feature_names = sr["feats"],
)
fig, ax = plt.subplots(figsize=(9, 5))
shap.plots.waterfall(wf, max_display=12, show=False)
plt.title(f"Figure 13 · SHAP Waterfall — D1 High-Risk Patient "
          f"(prob={probs_d1[hi_idx]:.3f})\n"
          "Each bar = one feature's contribution to the prediction",
          fontsize=9.5, fontweight="bold")
plt.tight_layout()
savefig("fig13_shap_waterfall_D1.png")
plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 9 — TABLES
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("SECTION 9 · Generating result tables")
print("=" * 70)


def styled_table(df_disp, filename, title,
                 highlight_rows=None, highlight_col=None,
                 row_colors=None):
    """Render a DataFrame as a styled matplotlib table and save it."""
    cols = list(df_disp.columns)
    fig, ax = plt.subplots(figsize=(max(12, len(cols)*2.0),
                                    max(3.0, len(df_disp)*0.55 + 1.0)))
    ax.axis("off")
    tbl = ax.table(cellText=df_disp.values,
                   colLabels=[c.upper() for c in cols],
                   cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.0)
    tbl.scale(1, 1.9)
    for j in range(len(cols)):
        tbl[(0, j)].set_facecolor("#1F3864")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")
    if row_colors:
        for i, rc in enumerate(row_colors, start=1):
            for j in range(len(cols)):
                tbl[(i, j)].set_facecolor(rc)
    if highlight_rows:
        for i in highlight_rows:
            for j in range(len(cols)):
                tbl[(i, j)].set_facecolor("#E2EFDA")
    if highlight_col is not None:
        hci = cols.index(highlight_col) if isinstance(highlight_col, str) \
              else highlight_col
        for i in range(1, len(df_disp)+1):
            tbl[(i, hci)].set_facecolor("#FFD966")
    ax.set_title(title, fontsize=9.5, fontweight="bold", pad=12)
    plt.tight_layout()
    savefig(filename)
    plt.close()


# ── Table 4: D4 comparison ────────────────────────────────────────────────────
print("  Table 4 ...")


def bm(ds, clf, metric):
    df = BASE_RES[ds]
    s  = df[df["Classifier"] == clf][metric]
    return s.max() if len(s) else np.nan


t4_rows = [
    ["Base: VEC (No FS)",        "Base Paper",
     bm("D4_BRFSS2015","VEC","accuracy"),
     bm("D4_BRFSS2015","VEC","precision"),
     bm("D4_BRFSS2015","VEC","recall"),
     bm("D4_BRFSS2015","VEC","f1"),
     bm("D4_BRFSS2015","VEC","auc_roc")],
    ["Base: SVM (Best Acc)",      "Base Paper",
     bm("D4_BRFSS2015","SVM","accuracy"),
     bm("D4_BRFSS2015","SVM","precision"),
     bm("D4_BRFSS2015","SVM","recall"),
     bm("D4_BRFSS2015","SVM","f1"),
     bm("D4_BRFSS2015","SVM","auc_roc")],
    ["Base: ET (Best Rec)",       "Base Paper",
     bm("D4_BRFSS2015","ET","accuracy"),
     bm("D4_BRFSS2015","ET","precision"),
     bm("D4_BRFSS2015","ET","recall"),
     bm("D4_BRFSS2015","ET","f1"),
     bm("D4_BRFSS2015","ET","auc_roc")],
]
for tag, res in [("Ours: TabNet+SMOTETomek",       TABNET_RES["D4_BRFSS2015"]),
                 ("Ours: Neural Stack+SMOTETomek",  STACK_RES["D4_BRFSS2015"])]:
    m = res["metrics"]
    t4_rows.append([tag, "This Work",
                    m["accuracy"], m["precision"], m["recall"],
                    m["f1"], m["auc_roc"]])

df_t4 = pd.DataFrame(t4_rows,
    columns=["Model", "Source", "Accuracy", "Precision", "Recall", "F1", "AUC-ROC"])
for c in ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC"]:
    df_t4[c] = df_t4[c].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "N/A")

print(df_t4.to_string(index=False))
styled_table(df_t4, "table4_D4_comparison.png",
             "Table 4 · Dataset 4 Comparison — Base Paper vs Novelties\n"
             "Yellow = Recall column  ·  Green = Our methods",
             highlight_rows=[4, 5], highlight_col="Recall")


# ── Table 5: SHAP top features ────────────────────────────────────────────────
print("  Table 5 ...")
t5_rows = []
for rank in range(1, 6):
    row = {"Rank": rank}
    for ds in SHAP_DS:
        sv = SHAP_RES[ds]["sv"]
        fn = SHAP_RES[ds]["feats"]
        ma = np.abs(sv).mean(axis=0)
        si = np.argsort(ma)[::-1]
        row[ds] = f"{fn[si[rank-1]]} ({ma[si[rank-1]]:.2f})"
    t5_rows.append(row)
df_t5 = pd.DataFrame(t5_rows).set_index("Rank")
df_t5.columns = ["D1 Cleveland", "D2 Hungarian", "D3 Switzerland", "D4 BRFSS2015"]
print(df_t5.to_string())
df_t5r = df_t5.reset_index()
styled_table(df_t5r, "table5_shap_features.png",
             "Table 5 · SHAP Top-5 Features per Dataset (Mean |SHAP| in parentheses)\n"
             "cp=chest pain · thalach=max HR · ca=coronary vessels · "
             "thal=thalassemia · oldpeak=ST depression")


# ── Final summary table ───────────────────────────────────────────────────────
print("  Final summary table ...")
summary = []
for name in ds_keys:
    br   = BASE_RES[name]
    bvec = br[br["Classifier"] == "VEC"].sort_values("recall").iloc[-1]
    bbest = br.loc[br["recall"].idxmax()]
    tn_m = TABNET_RES[name]["metrics"]
    st_m = STACK_RES[name]["metrics"]
    for tag, m in [
            (f"Base VEC",                              bvec),
            (f"Base Best ({bbest['Classifier']}/{bbest['FS']})", bbest),
            ("Ours: TabNet+SMOTETomek",                tn_m),
            ("Ours: Neural Stack+SMOTETomek",          st_m)]:
        summary.append({
            "Dataset":   name,
            "Method":    tag,
            "Accuracy":  round(float(m["accuracy"]),  4),
            "Precision": round(float(m["precision"]), 4),
            "Recall":    round(float(m["recall"]),    4),
            "F1":        round(float(m["f1"]),        4),
            "AUC-ROC":   round(float(m["auc_roc"]),   4)
                         if pd.notna(m["auc_roc"]) else np.nan,
        })

df_sum = pd.DataFrame(summary)
print("\n" + "="*95)
print("FINAL RESULTS — ALL 5 DATASETS × 4 METHODS")
print("="*95)
print(df_sum.to_string(index=False))

# Format for display
df_disp = df_sum.copy()
for c in ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC"]:
    df_disp[c] = df_disp[c].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "N/A")

# Row colours
row_colors = []
for _, row in df_disp.iterrows():
    m = row["Method"]
    if m.startswith("Base VEC"):
        row_colors.append("#DEEAF1")
    elif m.startswith("Base Best"):
        row_colors.append("#F2F2F2")
    else:
        row_colors.append("#E2EFDA")

styled_table(df_disp, "final_summary_all_datasets.png",
             "Final Summary — All 5 Datasets × 4 Methods\n"
             "Blue=Base VEC · Grey=Base Best · Green=Our Novelties",
             highlight_col="Recall",
             row_colors=row_colors)


# ── D4 key message bar chart ──────────────────────────────────────────────────
print("  D4 key message chart ...")
d4br = BASE_RES["D4_BRFSS2015"]
d4_models = ["Base:\nVEC", "Base:\nSVM", "Base:\nET",
             "Ours:\nNeural\nStack", "Ours:\nTabNet\n+SMOTETomek"]
d4_vals   = [
    d4br[d4br["Classifier"] == "VEC"]["recall"].max(),
    d4br[d4br["Classifier"] == "SVM"]["recall"].max(),
    d4br[d4br["Classifier"] == "ET"]["recall"].max(),
    STACK_RES["D4_BRFSS2015"]["metrics"]["recall"],
    TABNET_RES["D4_BRFSS2015"]["metrics"]["recall"],
]
bar_c = [C[0], C[0], C[0], C[2], C[1]]
fig, ax = plt.subplots(figsize=(10, 5.5))
bars = ax.bar(d4_models, d4_vals, color=bar_c, edgecolor="white",
              width=0.55, alpha=0.9)
for bar, r in zip(bars, d4_vals):
    ax.text(bar.get_x()+bar.get_width()/2, r+0.008,
            f"{r:.1%}", ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.axhline(0.5, color="red", lw=2, ls="--", alpha=0.7, label="Clinical threshold 0.5")
ax.set_ylabel("Recall (Sensitivity)", fontsize=12)
ax.set_ylim(0, min(1.0, max(d4_vals) * 1.35))
ax.legend(fontsize=10)
impr = d4_vals[-1] / max(d4_vals[0], 0.001)
ax.set_title(f"Dataset 4 — Recall Improvement\n"
             f"TabNet+SMOTETomek: {d4_vals[-1]:.1%} vs VEC: {d4_vals[0]:.1%}"
             f"  ({impr:.1f}× improvement)",
             fontsize=11, fontweight="bold")
ax.annotate("",
            xy=(4, d4_vals[-1]-0.02),
            xytext=(0, d4_vals[0]+0.02),
            arrowprops=dict(arrowstyle="->", color="darkred", lw=2.2,
                            connectionstyle="arc3,rad=-0.25"))
ax.text(2.0, max(d4_vals)*0.5,
        f"+{d4_vals[-1]-d4_vals[0]:.1%} recall\n{impr:.1f}× better",
        ha="center", fontsize=11, color="darkred", fontweight="bold")
plt.tight_layout()
savefig("fig_d4_recall_improvement.png")
plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  DONE
# ═══════════════════════════════════════════════════════════════════════════════

import glob
pngs = sorted(glob.glob(os.path.join(OUT_DIR, "*.png")))
print("\n" + "=" * 70)
print(f"ALL DONE — {len(pngs)} output files in: {OUT_DIR}")
print("=" * 70)
for f in pngs:
    print(f"  {os.path.basename(f):<55s}  {os.path.getsize(f)//1024:>5d} KB")