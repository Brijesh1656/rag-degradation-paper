"""Figure 3 (keyword drift). Reads logs.json; writes submission_v2/figure3.png. Computation taken from figall.py."""
import json, math, collections
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

D = json.load(open("logs.json")); assert len(D) == 550
BLUE, AMBER, RED, GRAY = "#378ADD", "#EF9F27", "#E24B4A", "#888780"
vec = TfidfVectorizer().fit([x["subQuery"] for x in D if x.get("subQuery")])
sess = collections.defaultdict(list)
for x in D: sess[x["sessionId"]].append(x)
pairs = collections.defaultdict(list)
for v in sess.values():
    v = sorted(v, key=lambda z: z["turnNumber"]); q = [z["subQuery"] for z in v]
    if len(q) < 2: continue
    M = vec.transform(q)
    for i in range(len(q)-1): pairs[i+1].append(float(cosine_similarity(M[i], M[i+1])[0, 0]))
K = [1, 2, 3]; dn = [len(pairs[k]) for k in K]; dm = [float(np.mean(pairs[k])) for k in K]
dci = [1.96*np.std(pairs[k], ddof=1)/math.sqrt(len(pairs[k])) for k in K]
assert dn == [147, 142, 108], dn
assert [f"{m:.3f}" for m in dm] == ["0.257", "0.247", "0.243"], dm
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .6, "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .5, "xtick.labelsize": 9, "ytick.labelsize": 9})
f, ax = plt.subplots(figsize=(5.5, 3.8)); ax.set_axisbelow(True)
ax.bar(["Turns 1–2", "Turns 2–3", "Turns 3–4"], dm, color=[BLUE, AMBER, RED], width=.5, yerr=dci, capsize=4, error_kw=dict(ecolor=GRAY, lw=1.5))
for i in range(3): ax.text(i, dm[i]+dci[i]+.005, f"{dm[i]:.3f}\n(n={dn[i]})", ha="center", va="bottom", fontsize=8.5, color=GRAY)
ax.set_ylim(0, .35); ax.set_xlabel("Consecutive turn pair", color=GRAY); ax.set_ylabel("Mean inter-turn cosine similarity", color=GRAY)
ax.set_title(""); ax.tick_params(colors=GRAY)
f.tight_layout(); f.savefig("submission_v2/figure3.png", dpi=150, bbox_inches="tight", facecolor="white", metadata={"Software": None})
print("OK", dn, [round(m, 4) for m in dm], [round(float(c), 4) for c in dci])
