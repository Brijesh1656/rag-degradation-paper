"""All 5 figures in one file. Reads logs.json; writes submission_v2/figure_all.png (anonymous: no system name)."""
import json, math, collections
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.gridspec as gridspec
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import roc_auc_score, roc_curve

D = json.load(open("logs.json")); assert len(D) == 550
T = [1, 2, 3, 4, 5]; col = lambda k, t: [x[k] for x in D if x["turnNumber"] == t]
assert [len(col("turnNumber", t)) for t in T] == [150, 147, 142, 108, 3]
BLUE, RED, AMBER, GREEN, GRAY, T5 = "#378ADD", "#E24B4A", "#EF9F27", "#1D9E75", "#888780", "#9A9A9A"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .6, "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .5})
bg = dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=.85)
fig = plt.figure(figsize=(11, 11)); gs = gridspec.GridSpec(3, 2, figure=fig, hspace=.45, wspace=.25)
fig.suptitle("Multi-turn retrieval across reasoning turns\n(n=150 sessions, 550 turns; Figures 1–2 error bands/bars ±1 SD)",
             fontsize=13, y=.96, color=GRAY)

def line(ax, key, color, fmt, ylab, title, alpha, off, bars):
    m = np.array([np.mean(col(key, t)) for t in T]); s = np.array([np.std(col(key, t)) for t in T])
    kw = dict(linewidth=2, marker="o", markersize=5, markerfacecolor="white", markeredgewidth=2)
    ax.plot(T[3:], m[3:], color=T5, lw=2, ls="--", zorder=2)
    for idx, c in ((slice(0, 4), color), (slice(4, 5), T5)):
        ax.errorbar(T[idx], m[idx], color=c, zorder=3, **kw, **(dict(yerr=s[idx], capsize=3, capthick=1.5) if bars else {}))
    ax.fill_between(T[:4], (m-s)[:4], (m+s)[:4], alpha=alpha, color=color); ax.fill_between(T[3:], (m-s)[3:], (m+s)[3:], alpha=alpha, color=T5)
    for t, v in zip(T, m):
        ax.annotate(fmt(v) + ("\n(n = 3)" if t == 5 else ""), (t, v), textcoords="offset points", xytext=(0, off), ha="center",
                    fontsize=8, color=T5 if t == 5 else color, bbox=bg)
    ax.set_xlabel("Reasoning turn", fontsize=9, color=GRAY); ax.set_ylabel(ylab, fontsize=9, color=GRAY)
    ax.set_title(title, fontsize=10); ax.set_xticks(T); ax.tick_params(colors=GRAY, labelsize=8)
line(fig.add_subplot(gs[0, 0]), "contextTokenCount", BLUE, lambda v: f"{v:.0f}", "Mean context tokens", "Figure 1: Context length growth", .15, 10, False)
line(fig.add_subplot(gs[0, 1]), "similarityScore", RED, lambda v: f"{v:.3f}", "Mean retrieval similarity", "Figure 2: Retrieval quality across turns", .10, 12, True)

# Fig 3 keyword drift
vec = TfidfVectorizer().fit([x["subQuery"] for x in D if x.get("subQuery")])
sess = collections.defaultdict(list)
for x in D: sess[x["sessionId"]].append(x)
pairs = collections.defaultdict(list)
for v in sess.values():
    v = sorted(v, key=lambda z: z["turnNumber"]); q = [z["subQuery"] for z in v]
    if len(q) < 2: continue
    M = vec.transform(q)
    for i in range(len(q)-1): pairs[i+1].append(float(cosine_similarity(M[i], M[i+1])[0, 0]))
K = [1, 2, 3]; dm = np.array([np.mean(pairs[k]) for k in K]); dn = [len(pairs[k]) for k in K]
dci = np.array([1.96*np.std(pairs[k], ddof=1)/math.sqrt(len(pairs[k])) for k in K]); assert dn == [147, 142, 108]
ax = fig.add_subplot(gs[1, 0])
ax.bar(["Turns 1–2", "Turns 2–3", "Turns 3–4"], dm, color=[BLUE, AMBER, RED], width=.5, zorder=3, yerr=dci, capsize=3, error_kw=dict(ecolor=GRAY, lw=1.2))
for i in range(3): ax.text(i, dm[i]+dci[i]+.005, f"{dm[i]:.3f}\n(n={dn[i]})", ha="center", va="bottom", fontsize=8, color=GRAY)
ax.set_ylim(0, .35); ax.set_xlabel("Consecutive turn pair", fontsize=9, color=GRAY); ax.set_ylabel("Inter-turn cosine similarity", fontsize=9, color=GRAY)
ax.set_title("Figure 3: Keyword drift (95% CI)", fontsize=10); ax.tick_params(colors=GRAY, labelsize=8)

# Fig 4 scatter (Tier 1)
t1 = [x for x in D if x["retrievalTier"] == 1]; cx = np.array([x["contextTokenCount"] for x in t1], float); sm = np.array([x["similarityScore"] for x in t1])
r, _ = stats.pearsonr(cx, sm); z = np.polyfit(cx, sm, 1); xs = np.linspace(cx.min(), cx.max(), 100)
ax = fig.add_subplot(gs[1, 1]); ax.scatter(cx, sm, color=GREEN, alpha=.5, s=20, edgecolors="none", zorder=3)
ax.plot(xs, np.polyval(z, xs), color=RED, lw=1.5, ls="--", label=f"r = {r:.3f}", zorder=4); ax.legend(fontsize=8, frameon=False, labelcolor=RED)
ax.set_xlabel("Context token count", fontsize=9, color=GRAY); ax.set_ylabel("Cosine similarity", fontsize=9, color=GRAY)
ax.set_title("Figure 4: Context length vs retrieval quality", fontsize=10); ax.tick_params(colors=GRAY, labelsize=8)

# Fig 5 ROC (turn-aware estimator, raw similarity, Cbase = mean turn-1 context)
L = [x for x in D if x.get("wasCorrect") is not None]; y = np.array([1 if x["wasCorrect"] else 0 for x in L])
tt = np.array([x["turnNumber"] for x in L], float); cc = np.array([x["contextTokenCount"] for x in L], float); gg = np.array([x["similarityScore"] for x in L])
cb = np.mean(col("contextTokenCount", 1)); conf = gg*np.exp(-.18*tt)*(1-.09*np.log(np.maximum(cc/cb, 1e-9)))
auc = roc_auc_score(y, conf); fpr, tpr, _ = roc_curve(y, conf); assert len(L) == 102 and abs(auc-.634) < .001
ax = fig.add_subplot(gs[2, :]); ax.plot(fpr, tpr, color=AMBER, lw=2, label=f"AUC = {auc:.2f} (exploratory; 8 incorrect labels)", zorder=3)
ax.plot([0, 1], [0, 1], color=GRAY, lw=1.5, ls="--", zorder=2); ax.legend(fontsize=9, frameon=False, loc="lower right", labelcolor=GRAY)
ax.set_xlabel("False positive rate", fontsize=9, color=GRAY); ax.set_ylabel("True positive rate", fontsize=9, color=GRAY)
ax.set_title("Figure 5: Confidence estimator ROC curve", fontsize=10); ax.tick_params(colors=GRAY, labelsize=8)
fig.savefig("submission_v2/figure_all.png", dpi=150, bbox_inches="tight", facecolor="white", metadata={"Software": None})
print("OK r=%.3f auc=%.3f" % (r, auc))