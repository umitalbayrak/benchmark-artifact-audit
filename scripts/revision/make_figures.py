"""Figures 3 and 4 of the revised paper, drawn from the revision result files.
TRSAv1 and winvoker transformer values are the three-epoch runs; TMRD and TMPR are the released one-epoch runs.

Usage (repo root): python3 scripts/revision/make_figures.py <out_dir> [<json_dir>]
<json_dir> holds rev_results.json, rev_extra.json and rev_is2.json (default: release_data/results/revision)."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kendalltau

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
J = Path(sys.argv[2] if len(sys.argv) > 2 else "release_data/results/revision")
R, X, G = (json.load(open(J / f"{n}.json")) for n in ("rev_results", "rev_extra", "rev_is2"))
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#444444"})
M = ["tfidf", "berturk", "xlmr"]
NAME = {"tfidf": "TF-IDF+LR", "berturk": "BERTurk", "xlmr": "XLM-R", "llm": "Qwen3-8B†"}
COL = {"tfidf": "#2a78d6", "berturk": "#eb6834", "xlmr": "#1baf7a", "llm": "#e8a100"}
MARK = {"tfidf": "o", "berturk": "s", "xlmr": "D", "llm": "^"}
META = {"Creator": "make_figures.py", "CreationDate": None}

def values(d, m):
    """(dirty, clean, gold, (ci_low, ci_high))"""
    if d in ("TRSAv1", "winvoker"):
        c = G["more_epochs"][d]["e3_epoch3"]; v = c["models"][m]
        return v["dirty"], v["clean"], v["gold"], c["gold_f1_ci"][m]
    v = R[d]["dirty_clean"][m]
    return v["dirty"], v["clean"], R[d]["gold_f1"][m], R[d]["boot_gold"]["ci"][m]

def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata=META)
    fig.savefig(OUT / f"{name}.png", dpi=600); plt.close(fig); print(name)

# ---------------------------------------------------------------- Figure 3
fig, axes = plt.subplots(1, 4, figsize=(7.33, 3.34))
off = {"tfidf": -0.07, "berturk": 0.0, "xlmr": 0.07}
for ax, d in zip(axes, ["winvoker", "TRSAv1", "TMRD", "TMPR"]):
    for m in M:
        di, cl, go, (lo, hi) = values(d, m)
        x = [0, 1, 2 + off[m]]
        ax.plot(x, [di, cl, go], color=COL[m], marker=MARK[m], ms=5.5, mec="white", mew=0.8, lw=1.6, label=NAME[m], zorder=3)
        ax.vlines(x[2], lo, hi, color=COL[m], lw=1.0, zorder=2)
        print(f"  fig3 {d:9s} {m:8s} dirty {di:.4f} clean {cl:.4f} gold {go:.4f} [{lo:.4f}, {hi:.4f}]")
    ax.set_title(d, fontsize=9, fontweight="bold"); ax.set_xticks([0, 1, 2], ["dirty", "clean", "gold"]); ax.set_xlim(-0.35, 2.35)
    ax.grid(color="#dddddd", lw=0.6); ax.set_axisbelow(True); ax.tick_params(labelsize=8)
axes[0].set_ylabel("Macro-F1")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.065), fontsize=8)
fig.text(0.5, 0.018, "Lines: mean of 3 seeds; gold whiskers: 95% stratified bootstrap CI. Y-axes differ by panel.\n"
         "winvoker and TRSAv1: BERTurk and XLM-R trained for 3 epochs.", ha="center", va="bottom", fontsize=6.3, color="#333333", linespacing=1.4)
fig.subplots_adjust(left=0.075, right=0.99, top=0.92, bottom=0.265, wspace=0.38)
save(fig, "Figure3")

# ---------------------------------------------------------------- Figure 4
d = "TMPR"; allm = M + ["llm"]
dirty = {m: R[d]["dirty_f1"][m] for m in M}; dirty["llm"] = X[d]["llm"][0]
gold = {m: R[d]["gold_f1"][m] for m in allm}; ci = {m: R[d]["boot_gold"]["ci"][m] for m in allm}
rank = lambda s: {m: i + 1 for i, m in enumerate(sorted(s, key=lambda k: -s[k]))}
rd, rg = rank(dirty), rank(gold)
tau = kendalltau([dirty[m] for m in M], [gold[m] for m in M]).statistic
share = R[d]["boot_gold"]["share_boot_rank_equals_benchmark"]
fig, ax = plt.subplots(figsize=(5.58, 3.93))
off = {"tfidf": -0.04, "berturk": -0.015, "xlmr": 0.015, "llm": 0.04}
nudge_d = {"tfidf": 0.0030, "xlmr": -0.0030}          # label offsets only, so that close values stay readable
nudge_g = {"xlmr": 0.0035, "berturk": -0.0035}
for m in allm:
    x = [0, 1 + off[m]]
    ax.plot(x, [dirty[m], gold[m]], color=COL[m], marker=MARK[m], ms=7, mec="white", mew=1, lw=2, ls="--" if m == "llm" else "-", zorder=3)
    ax.vlines(x[1], *ci[m], color=COL[m], lw=1.1, zorder=2)
    ax.text(-0.06, dirty[m] + nudge_d.get(m, 0), f"{NAME[m]}  #{rd[m]}", ha="right", va="center", fontsize=7.5)
    ax.text(1.09, gold[m] + nudge_g.get(m, 0), f"#{rg[m]}  {gold[m]:.3f}", ha="left", va="center", fontsize=7.5)
    print(f"  fig4 {m:8s} dirty {dirty[m]:.4f} (#{rd[m]})  gold {gold[m]:.4f} (#{rg[m]}) [{ci[m][0]:.4f}, {ci[m][1]:.4f}]")
ax.set_xlim(-0.55, 1.4); ax.set_xticks([0, 1], ["Benchmark test (dirty)", "Human-validated gold"])
ax.set_ylabel("Macro-F1"); ax.set_ylim(0.65, 0.99); ax.grid(axis="y", color="#dddddd", lw=0.6); ax.set_axisbelow(True)
ax.set_title("TMPR: one-sided label corruption changes the ranking", fontsize=9, fontweight="bold")
fig.text(0.02, 0.018, f"Three trained models: Kendall τ(dirty, gold) = {tau:.2f}".replace("-", "−") +
         f"; bootstrap share with identical ranking = {100 * share:.0f}%.\n"
         "Benchmark: mean of 3 seeds (LLM: full test, single run). Gold whiskers: 95% CI.\n† Secondary zero-shot analysis (dashed).",
         ha="left", va="bottom", fontsize=6.6, color="#333333", linespacing=1.5)
fig.subplots_adjust(left=0.105, right=0.985, top=0.93, bottom=0.19)
save(fig, "Figure4")
