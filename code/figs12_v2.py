"""Figures 1 and 2 with turn 5 (n = 3) in gray. Reads logs.json; writes only into submission_v2/."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = json.load(open("logs.json"))
T = [1, 2, 3, 4, 5]
col = lambda k, t: [x[k] for x in D if x["turnNumber"] == t]
n = [len(col("turnNumber", t)) for t in T]
assert len(D) == 550 and n == [150, 147, 142, 108, 3]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .6, "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .5, "xtick.major.size": 3,
    "ytick.major.size": 3, "xtick.labelsize": 9, "ytick.labelsize": 9})
BLUE, RED, GRAY, T5 = "#378ADD", "#E24B4A", "#888780", "#9A9A9A"
bg = dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=.85)
def fig(key, color, fmt, ylab, title, out, alpha, off, bars):
    m = np.array([np.mean(col(key, t)) for t in T]); s = np.array([np.std(col(key, t)) for t in T])  # ddof=0, as before
    f, ax = plt.subplots(figsize=(5.5, 3.8))
    kw = dict(linewidth=2, marker="o", markersize=6, markerfacecolor="white", markeredgewidth=2)
    err = lambda i: dict(yerr=s[i], capsize=4, capthick=1.5) if bars else {}
    ax.plot(T[3:], m[3:], color=T5, linewidth=2, linestyle="--", zorder=2)
    for idx, c in ((slice(0, 4), color), (slice(4, 5), T5)):
        ax.errorbar(T[idx], m[idx], color=c, zorder=3, **kw, **err(idx))
    ax.fill_between(T[:4], (m-s)[:4], (m+s)[:4], alpha=alpha, color=color)
    ax.fill_between(T[3:], (m-s)[3:], (m+s)[3:], alpha=alpha, color=T5)
    for t, v in zip(T, m):
        ax.annotate(fmt(v) + ("\n(n = 3)" if t == 5 else ""), (t, v), textcoords="offset points", xytext=(0, off),
                    ha="center", fontsize=8.5, color=T5 if t == 5 else color, fontweight="medium", bbox=bg)
    ax.set_xlabel("Reasoning turn number", color=GRAY); ax.set_ylabel(ylab, color=GRAY)
    ax.set_title(""); ax.set_xticks(T); ax.tick_params(colors=GRAY)
    f.tight_layout(); f.savefig(f"submission_v2/{out}", dpi=150, bbox_inches="tight", facecolor="white", metadata={"Software": None}); plt.close(f)
fig("contextTokenCount", BLUE, lambda v: f"{v:.0f}", "Mean context token count", "Figure 1: Context length growth across turns", "figure1.png", .15, 12, False)
fig("similarityScore", RED, lambda v: f"{v:.3f}", "Mean retrieval relevance score", "Figure 2: Retrieval quality across turns", "figure2.png", .10, 14, True)
