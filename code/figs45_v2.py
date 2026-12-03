"""Figures 4 and 5 (no in-image titles). Reads logs.json; writes submission_v2/. Plot code follows figs_orig.py."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
D = json.load(open("logs.json")); assert len(D) == 550
AMBER, GREEN, RED, GRAY = "#EF9F27", "#1D9E75", "#E24B4A", "#888780"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .6, "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .5, "xtick.major.size": 3,
    "ytick.major.size": 3, "xtick.labelsize": 9, "ytick.labelsize": 9})
def save(f, ax, x, y, out):
    ax.set_xlabel(x, color=GRAY); ax.set_ylabel(y, color=GRAY); ax.set_title(""); ax.tick_params(colors=GRAY)
    f.tight_layout(); f.savefig(f"submission_v2/{out}", dpi=150, bbox_inches="tight", facecolor="white", metadata={"Software": None}); plt.close(f)
t1 = [x for x in D if x["retrievalTier"] == 1]; assert len(t1) == 547
c = np.array([x["contextTokenCount"] for x in t1], float); s = np.array([x["similarityScore"] for x in t1])
r = stats.pearsonr(c, s)[0]; assert f"{r:.3f}" == "-0.283"
f, ax = plt.subplots(figsize=(5.5, 3.8)); xl = np.linspace(c.min(), c.max(), 100)
ax.scatter(c, s, color=GREEN, alpha=.55, s=30, edgecolors="none", zorder=3)
ax.plot(xl, np.polyval(np.polyfit(c, s, 1), xl), color=RED, linewidth=1.5, linestyle="--", label=f"r = {r:.3f}", zorder=4)
ax.legend(fontsize=9, frameon=False, loc="upper right", labelcolor=RED)
save(f, ax, "Context token count", "Cosine similarity score", "figure4.png")
L = [x for x in D if x.get("wasCorrect") is not None]; y = np.array([int(bool(x["wasCorrect"])) for x in L]); assert (len(y), y.sum()) == (102, 94)
t, cc, g = (np.array([x[k] for x in L], float) for k in ("turnNumber", "contextTokenCount", "similarityScore"))
cb = np.mean([x["contextTokenCount"] for x in D if x["turnNumber"] == 1])
conf = g*np.exp(-.18*t)*(1-.09*np.log(np.maximum(cc/cb, 1e-9)))
auc = roc_auc_score(y, conf); assert f"{auc:.3f}" == "0.634"; fpr, tpr, _ = roc_curve(y, conf)
f, ax = plt.subplots(figsize=(5.5, 3.8))
ax.plot(fpr, tpr, color=AMBER, linewidth=2, label=f"AUC = {auc:.2f}", zorder=3); ax.plot([0, 1], [0, 1], color=GRAY, linewidth=1.5, linestyle="--", zorder=2)
ax.legend(fontsize=9, frameon=False, loc="lower right", labelcolor=GRAY)
save(f, ax, "False positive rate", "True positive rate", "figure5.png")
print("OK r=%.3f auc=%.3f" % (r, auc))
