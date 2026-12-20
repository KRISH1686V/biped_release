import glob, json
"""17 Nov 2026: paper figures from compare_primary (confirmatory protocol). fig_fronts_v4: speed against mean normalized cost; fig_r17w_sweep_v4: r17w's
achieved costs against r(u) and 2 r(u), satisfaction and speed against u. Palette: the dataviz skill's reference categorical slots 1-5 in fixed order."""
import importlib.util, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "BipedRobot", "evaluation")
s_ = importlib.util.spec_from_file_location("pa", os.path.join(HERE, "primary_analysis.py")); pa = importlib.util.module_from_spec(s_); s_.loader.exec_module(pa)
r, R05 = pa.r, pa.R05
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures_v4")
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7b52c7"]; INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.5, "lines.markersize": 4})
DIAG = (1, 0.75, 0.5, 0.25, 0)


def sweep(arm):
    D = pa.load(arm); X = []
    for u in DIAG:
        rows = [pa.seedrow(D[s], [u] * 3, R05) for s in sorted(D)]
        X.append((np.mean([np.mean(x["c"] / R05) for x in rows]), np.mean([x["speed"] for x in rows]),
                  np.std([np.mean(x["c"] / R05) for x in rows], ddof=1) / np.sqrt(len(rows)), np.std([x["speed"] for x in rows], ddof=1) / np.sqrt(len(rows))))
    return np.array(X), len(D)


def single(arms, tag=""):
    X = []
    for a in arms:
        D = pa.load(a, tag); rows = [pa.seedrow(D[s], [1, 1, 1], R05) for s in sorted(D)]
        X.append((np.mean([np.mean(x["c"] / R05) for x in rows]), np.mean([x["speed"] for x in rows]),
                  np.std([np.mean(x["c"] / R05) for x in rows], ddof=1) / np.sqrt(len(rows)), np.std([x["speed"] for x in rows], ddof=1) / np.sqrt(len(rows))))
    return np.array(X)


fig, ax = plt.subplots(1, 2, figsize=(7.16, 3.5), sharey=True)
# (a) one policy for every budget
for k, (arm, lab) in enumerate((("r17w", "Method"), ("deploylong21mr17wL", "Method, 3x steps"), ("c17ep", "Episode-total budget"),
                                ("c17lagK", "Limit-conditioned Lagrangian"), ("c17wc", "Budget-weighted penalty"))):
    X, n = sweep(arm)
    ax[0].errorbar(X[:, 0], X[:, 1], xerr=X[:, 2], yerr=X[:, 3], color=C[k], marker="o", capsize=0, elinewidth=0.6, label=f"{lab}, {n} seeds")
X, _ = sweep("r17w")
for (c, v), u in zip(X[:, :2], DIAG):
    if u in (1, 0.5, 0): ax[0].annotate(f"u={u:g}", (c, v), textcoords="offset points", xytext=(2, -11), fontsize=6.5, color=C[0])
ax[0].set_title("(a) One policy for every budget (sweep of u)", fontsize=8, color=INK, loc="left"); ax[0].set_xlabel("mean cost per step / r(0.5)"); ax[0].set_ylabel("forward speed, m/s")
ax[0].legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
# (b) one policy per limit or setting, and budgets-off controls
ax[1].plot(X[:, 0], X[:, 1], color="#b9b8b3", marker="o", label="Method, for reference")
for k, (arms, tag_list, lab) in enumerate(((["c17lagBmid", "c17lagCtight", "c17lagCmin"], None, "Per-limit Lagrangian (u 0.5, 0.25, 0)"),
                                          (["c17catmid", "c17cattight", "c17catmin"], None, "Constraints as terminations (u 0.5, 0.25, 0)"),  # 21 Nov 2026
                                          (["c17pen01", "c17pen03", "c17pen10"], None, "Fixed penalty (0.1, 0.3, 1.0)"),
                                          (["c17plain"], ["", "_cmd0.08", "_cmd0.06", "_cmd0.04"], "Budgets off, trained 0.08-0.12 m/s"),
                                          (["c17plainW"], ["", "_cmd0.08", "_cmd0.06", "_cmd0.04"], "Budgets off, trained 0.03-0.12 m/s"))):
    Y = single(arms) if tag_list is None else np.vstack([single(arms, t) for t in tag_list])
    ax[1].errorbar(Y[:, 0], Y[:, 1], xerr=Y[:, 2], yerr=Y[:, 3], color=C[k + 1], marker="s" if tag_list is None else "^", capsize=0, elinewidth=0.6,
                   linestyle="--" if tag_list is not None else "none", label=lab + (" (commands 0.1-0.04)" if tag_list else ""))
ax[1].set_title("(b) One policy per limit; budgets off", fontsize=8, color=INK, loc="left"); ax[1].set_xlabel("mean cost per step / r(0.5)")
ax[1].legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
for a in ax: a.set_xlim(left=0)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_fronts_v4.pdf"); fig.savefig(f"{OUT}/fig_fronts_v4.png", dpi=200); plt.close(fig)

# r17w sweep: achieved cost vs r(u), 2r(u); satisfaction; speed
M = pa.load("r17w"); us = np.array(DIAG); names = ("flight", "slip", "joint shake")
fig, ax = plt.subplots(1, 5, figsize=(7.4, 2.45))
for k in range(3):
    per = np.array([[pa.res(M[s], [u] * 3)["cost_per_step"][k] for u in DIAG] for s in sorted(M)])
    for row in per: ax[k].plot(us, row, color=C[0], alpha=0.25, linewidth=0.7)
    ax[k].plot(us, per.mean(axis=0), color=C[0], marker="o", label="Method, mean of 10 seeds")
    uu = np.linspace(0, 1, 50); ax[k].plot(uu, r(np.tile(uu[:, None], 3))[:, k], color=INK2, linestyle="--", linewidth=1, label="rate r(u)")
    ax[k].plot(uu, 2 * r(np.tile(uu[:, None], 3))[:, k], color=INK2, linestyle=":", linewidth=1, label="window ceiling 2r(u)")
    ax[k].set_yscale("log"); ax[k].set_title(names[k], fontsize=8, color=INK, loc="left"); ax[k].set_xlabel("u (all budgets)")
ax[0].set_ylabel("cost per step"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=6.5, loc="lower center", ncol=3)
EXD = {json.load(open(f))["seed"]: json.load(open(f)) for f in glob.glob(os.path.join(HERE, "compare_exact", "deploylong7mr17w_s[0-9][0-9].json"))}  # 18 Nov: exact satisfaction
kk = lambda u: ",".join(f"{v:g}" for v in [u] * 3)
win = [np.mean([pa.res(EXD[s], [u] * 3)["exact"][kk(u)]["window_ok"] for s in sorted(EXD)]) for u in DIAG]; avg = [np.mean([pa.res(EXD[s], [u] * 3)["exact"][kk(u)]["average_ok"] for s in sorted(EXD)]) for u in DIAG]
spd = [np.mean([pa.res(M[s], [u] * 3)["speed"] for s in sorted(M)]) for u in DIAG]
ax[3].plot(us, np.array(win) * 100, color=C[0], marker="o", label="window"); ax[3].plot(us, np.array(avg) * 100, color=C[1], marker="s", label="average")
ax[3].set_ylim(0, 105); ax[3].set_xlabel("u (all budgets)"); ax[3].set_title("satisfaction, %", fontsize=8, color=INK, loc="left")
ax[3].legend(fontsize=6, loc="lower right")
sp = np.array([[pa.res(M[s], [u] * 3)["speed"] for u in DIAG] for s in sorted(M)])
for row in sp: ax[4].plot(us, row, color=C[0], alpha=0.25, linewidth=0.7)
ax[4].plot(us, sp.mean(axis=0), color=C[0], marker="o"); ax[4].set_ylim(0, 0.11); ax[4].set_xlabel("u (all budgets)"); ax[4].set_title("speed, m/s", fontsize=8, color=INK, loc="left")
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(f"{OUT}/fig_r17w_sweep_v4.pdf"); fig.savefig(f"{OUT}/fig_r17w_sweep_v4.png", dpi=200); plt.close(fig)
print("figures written")

# switch figure (fig:switch): needs compare_traces/ (switch_traces.sh)
import glob, json
TR = sorted(glob.glob(os.path.join(HERE, "compare_traces", "deploylong7mr17w_s*.json")))
if len(TR) >= 10:
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.3)); k_names = ("flight", "slip", "joint shake")
    for d_i, (sw, lab, col) in enumerate((("1,1,1>0,0,0", "u 1 -> 0 at step 250", C[0]), ("0,0,0>1,1,1", "u 0 -> 1 at step 250", C[1]))):
        Cs, Xs = [], []
        for f in TR:
            d = json.load(open(f)); s_ = [x for x in d["switches"] if x["switch"] == sw][0]
            if "trace" in s_: Cs.append(np.array(s_["trace"]["cost"])); Xs.append(np.array(s_["trace"]["x"]))
        Cm, Xm = np.mean(Cs, axis=0), np.mean(Xs, axis=0); t_ = np.arange(500) * 0.02
        for k in range(3):
            mv = np.convolve(Cm[k], np.ones(100) / 100, mode="valid")  # 2-s moving window, ending at each step
            ax[k].plot(t_[99:], mv / R05[k], color=col, label=lab)
        v = (Xm[50:] - Xm[:-50]) / 1.0  # 1-s moving speed
        ax[3].plot(t_[50:], v, color=col, label=lab)
    for k in range(3): ax[k].set_title(k_names[k] + " / r(0.5), 2-s mean", fontsize=8, color=INK, loc="left"); ax[k].axvline(5.0, color=INK2, linewidth=0.8, linestyle=":"); ax[k].set_xlabel("time, s")
    ax[3].set_title("speed, m/s (1-s mean)", fontsize=8, color=INK, loc="left"); ax[3].axvline(5.0, color=INK2, linewidth=0.8, linestyle=":"); ax[3].set_xlabel("time, s")
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=6.5, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(f"{OUT}/fig_switch_v4.pdf"); fig.savefig(f"{OUT}/fig_switch_v4.png", dpi=200); plt.close(fig); print("switch figure written")
