"""
04_shap_reported_model.py
-------------------------
SHAP for the model the manuscript actually reports, with the numbers written
to a file so the text can be filled from data rather than typed by hand.

THE PROBLEM THIS FIXES. The manuscript states the top five dimensions are
710, 1116, 99, 435 and 985 with mean |SHAP| of 0.26, 0.25, 0.24, 0.23 and
0.22. Those cannot have come from the reported model:

  * scripts/shap_analysis.py -- which produced results/shap_importance.png,
    i.e. Figure 4 -- trains RandomForestClassifier(n_estimators=10,
    max_depth=6) on an 80/20 split and explains 50 samples.
  * scripts/figure_shap_beeswarm.py -- which produced Figure 5 -- trains
    n_estimators=100 on the 80/10/10 split and explains 500 samples.
  * The model whose performance is reported is the n_estimators=100 one.

So Figures 4 and 5 come from two different models, and neither is guaranteed
to be the one in Table 1. Figure 4 is from a 10-tree depth-6 stump forest
that was never evaluated.

Separately, those five values are implausibly large and suspiciously evenly
spaced. SHAP values for a probability output are on the probability scale,
and the positive class has a 4% base rate, so the total output range for a
single prediction is bounded well below 1. A mean |SHAP| of 0.26 for one
dimension out of 1280 would mean that dimension alone routinely moves the
predicted probability by a quarter. Do not publish these numbers unless this
script reproduces them.

Run:  python scripts/04_shap_reported_model.py
Out:  results/shap_values_top50.tsv    <- quote the paper's numbers from here
      results/shap_importance_bar.png/.pdf
      results/shap_beeswarm.png/.pdf
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shap
from sklearn.ensemble import RandomForestClassifier

SEED = 42
N_EXPLAIN = 1000
EMB = "esm2_650m"
Path("results").mkdir(parents=True, exist_ok=True)

print("Loading ...")
data = pq.ParquetFile("data/bldb_labelled.parquet").read(
    columns=[EMB, "carbapenemase"]).to_pandas()
X = np.stack(data[EMB].values).astype(np.float32)
y = data["carbapenemase"].to_numpy()

# Use exactly the split and hyperparameters that produced Table 1.
splits = pd.read_parquet("results/splits.parquet")
s = splits["split_random"].to_numpy()
tr, te = s == "train", s == "test"

print(f"Training the reported configuration on {tr.sum()} sequences ...")
rf = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1,
                            class_weight="balanced")
rf.fit(X[tr], y[tr])

X_test = X[te]
y_test = y[te]

# Explain a stratified subsample: all positives plus a random negative draw,
# so the positive class is not swamped out of the beeswarm.
rng = np.random.default_rng(SEED)
pos_idx = np.flatnonzero(y_test == 1)
neg_idx = np.flatnonzero(y_test == 0)
n_neg = max(0, N_EXPLAIN - len(pos_idx))
sample = np.concatenate([pos_idx, rng.choice(neg_idx, size=min(n_neg, len(neg_idx)),
                                             replace=False)])
rng.shuffle(sample)
X_s = X_test[sample]
y_s = y_test[sample]
print(f"Explaining {len(X_s)} test sequences ({int(y_s.sum())} positive) ...")

explainer = shap.TreeExplainer(rf)
sv = explainer.shap_values(X_s, check_additivity=False)

# Normalise the many shapes shap has returned across versions.
if isinstance(sv, list):
    sv_pos = sv[1]
elif isinstance(sv, np.ndarray) and sv.ndim == 3:
    sv_pos = sv[..., 1]
else:
    sv_pos = sv
sv_pos = np.asarray(sv_pos)
assert sv_pos.shape == X_s.shape, f"unexpected SHAP shape {sv_pos.shape} vs {X_s.shape}"

mean_abs = np.abs(sv_pos).mean(axis=0)
order = np.argsort(mean_abs)[::-1]

top = pd.DataFrame({
    "rank": np.arange(1, 51),
    "dimension": order[:50],
    "mean_abs_shap": mean_abs[order[:50]],
    "mean_signed_shap": sv_pos[:, order[:50]].mean(axis=0),
})
top.to_csv("results/shap_values_top50.tsv", sep="\t", index=False, float_format="%.6f")

print("\nTop 10 dimensions by mean |SHAP| (use THESE in the manuscript):")
print(top.head(10).to_string(index=False, float_format=lambda v: f"{v:.5f}"))
print(f"\nSum of mean|SHAP| over all 1280 dims: {mean_abs.sum():.5f}")
print(f"Share carried by the top 5:            "
      f"{100 * mean_abs[order[:5]].sum() / mean_abs.sum():.2f}%")
print(f"Share carried by the top 20:           "
      f"{100 * mean_abs[order[:20]].sum() / mean_abs.sum():.2f}%")
print("\nIf the top-5 share is small, DROP the claim that a sparse subspace")
print("drives the predictions -- 1280 dimensions each contributing a little is")
print("the opposite of sparse, and the current text asserts sparsity.")

names = [f"dim_{i}" for i in range(X.shape[1])]

plt.figure()
shap.summary_plot(sv_pos, X_s, feature_names=names, plot_type="bar",
                  show=False, max_display=20)
plt.title("Mean |SHAP| by ESM-2 dimension")
plt.tight_layout()
plt.savefig("results/shap_importance_bar.png", dpi=300, bbox_inches="tight")
plt.savefig("results/shap_importance_bar.pdf", bbox_inches="tight")
plt.close()

plt.figure()
shap.summary_plot(sv_pos, X_s, feature_names=names, plot_type="dot",
                  show=False, max_display=20)
plt.title("SHAP value distribution by ESM-2 dimension")
plt.tight_layout()
plt.savefig("results/shap_beeswarm.png", dpi=300, bbox_inches="tight")
plt.savefig("results/shap_beeswarm.pdf", bbox_inches="tight")
plt.close()

print("\nWrote results/shap_values_top50.tsv and both figures "
      "(same model, same split, same subsample).")
