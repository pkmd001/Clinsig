"""Figure 2: classification of each demonstration result across all possible MCIDs (tipping points)."""
import math
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from clinsig import tipping_points

rows = [  # label, benefit-oriented CI (pp), illustrative MCID, meaningful-side word
    ("Surgeon's birthday\n(30-day mortality)", tipping_points(-2.6092540048343773, -0.39850145054297104), 1.0, "harm"),
    ("Friday vs Monday\n(30-day mortality)", tipping_points(-0.29609091267234133, -0.241719488250915), 0.5, "harm"),
    ("Carotid endarterectomy\n(5-yr stroke or periop. death)", tipping_points(3.0, 7.8), 4.0, "benefit"),
]
lo_x, hi_x = 0.05, 20
fig, ax = plt.subplots(figsize=(7.0, 3.6))
shade = {"meaningful": "0.25", "inconclusive": "0.65", "trivial": "0.9"}
for i, (lab, tp, m, side) in enumerate(rows):
    y = len(rows) - 1 - i
    mm = tp["meaningful_benefit_max_mcid"] or tp["meaningful_harm_max_mcid"]
    t = tp["trivial_above_mcid"]
    segs = [(lo_x, mm, "meaningful"), (mm, t, "inconclusive"), (t, hi_x, "trivial")]
    for a, b, k in segs:
        ax.barh(y, b - a, left=a, height=0.45, color=shade[k], edgecolor="black", linewidth=0.5)
    ax.plot([m], [y], marker="v", color="black", markersize=8, zorder=5)
    # conservative display, as in ClinSig's statements
    mm_s = math.floor(mm * 100) / 100; t_s = math.ceil(t * 100) / 100
    ax.text(mm, y - 0.31, f"{mm_s:.2f}", ha="right", va="top", fontsize=7)
    ax.text(t, y - 0.31, f"{t_s:.2f}", ha="left", va="top", fontsize=7)
ax.set_xscale("log"); ax.set_xlim(lo_x, hi_x)
ax.set_ylim(-0.75, len(rows) - 0.5)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8)
ticks = [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20]
ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks], fontsize=8)
ax.set_xlabel("MCID (percentage points)", fontsize=8.5)
import numpy as np
inv = lambda v: 100 / np.clip(v, 1e-9, None)
top = ax.secondary_xaxis("top", functions=(inv, inv))
top.minorticks_off()
top.set_xticks([2000, 1000, 400, 200, 100, 50, 20, 10, 5])
top.set_xticklabels(["2000", "1000", "400", "200", "100", "50", "20", "10", "5"], fontsize=8)
top.set_xlabel("Equivalent threshold NNT (100 / MCID)", fontsize=8.5)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
h = [Patch(facecolor=shade["meaningful"], edgecolor="black", label="Clinically meaningful"),
     Patch(facecolor=shade["inconclusive"], edgecolor="black", label="Inconclusive"),
     Patch(facecolor=shade["trivial"], edgecolor="black", label="Clinically trivial"),
     Line2D([], [], marker="v", color="black", linestyle="", label="Illustrative MCID")]
ax.legend(handles=h, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=False)
for s in ("right",): ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("Figure2.tiff", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
fig.savefig("Figure2_preview.png", dpi=110)
