import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows = [("Meaningful benefit", 1.7, 1.2, 2.2), ("Meaningful harm", -1.6, -2.1, -1.2),
        ("Clinically trivial", 0.45, 0.15, 0.8), ("Inconclusive, benefit possible", 0.9, 0.3, 1.6),
        ("Inconclusive, harm possible", -0.5, -1.5, 0.4), ("Inconclusive, both possible", 0.05, -1.6, 1.7)]
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.axvspan(-1, 1, color="0.9", zorder=0)
for x in (-1, 1): ax.axvline(x, color="0.4", ls="--", lw=0.8)
ax.axvline(0, color="0.6", lw=0.8)
for i, (lab, d, lo, hi) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="s", color="black", capsize=4, ms=5, lw=1.5)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8.5)
ax.set_xticks([-1, 0, 1]); ax.set_xticklabels(["−MCID", "0", "+MCID"], fontsize=8.5)
ax.set_xlim(-2.4, 2.6); ax.set_ylim(-0.6, len(rows) - 0.4)
ax.text(0, len(rows) - 0.45, "Clinical-relevance margins (±MCID)", ha="center", va="bottom", fontsize=8, color="0.3")
ax.text(1.25, 3, "excludes 0: statistically\nsignificant, clinically trivial", fontsize=7.5, va="center", color="0.2")
ax.set_xlabel("Benefit-oriented absolute risk difference (95% CI)\n← favors comparator            favors intervention →", fontsize=8.5)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("Figure1.tiff", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
fig.savefig("Figure1_preview.png", dpi=110)
