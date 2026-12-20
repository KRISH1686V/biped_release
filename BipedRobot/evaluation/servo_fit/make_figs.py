"""Figures for servo_fit.md (PDF and PNG, ../figures/). Reads ../data/*.json, ../data/robot_causal.npz; re-runs the hanging replays for FRF curves.
Colours: reference palette slots 1-3 (blue #2a78d6, orange #eb6834, aqua #1baf7a); robot in ink #0b0b0b with a grey quartile band."""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import sflib as L  # noqa: E402
import sim_eval as S  # noqa: E402
import step_eval as E  # noqa: E402
import fit as FIT  # noqa: E402

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data") + "/"
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures") + "/"
INK, GREY, BLUE, ORANGE, AQUA = "#0b0b0b", "#9a9893", "#2a78d6", "#eb6834", "#1baf7a"
TITLES = {"hip_yaw": "Hip yaw", "hip_pitch": "Hip pitch", "hip_roll": "Hip roll", "knee": "Knee", "ankle_pitch": "Ankle pitch", "ankle_roll": "Ankle roll"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                     "lines.linewidth": 1.6, "legend.frameon": False})


def save(fig, name):
    fig.savefig(FIG + name + ".pdf", bbox_inches="tight")
    fig.savefig(FIG + name + ".png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_robot():
    z = np.load(D + "robot_causal.npz")
    f = z["f"]
    m = (f >= 0.5) & (f <= 24)
    fig, ax = plt.subplots(2, 6, figsize=(15, 5.2), sharex=True)
    for c, t in enumerate(L.JTYPES):
        for cond, col, lab in (("hang_s0.3", INK, "hanging, 30% action (small)"), ("hang_s1.0", ORANGE, "hanging, 100% action (large)"),
                               ("supported", BLUE, "supported, 20-60% action")):
            g, q, ph = z[f"{cond}|{t}|ARX"], z[f"{cond}|{t}|ARX_q"], z[f"{cond}|{t}|ARX_ph"]
            if cond == "hang_s0.3":
                ax[0, c].fill_between(f[m], q[0][m], q[1][m], color=GREY, alpha=0.35, lw=0)
            ax[0, c].plot(f[m], g[m], color=col, label=lab)
            ax[1, c].plot(f[m], np.degrees(ph[m]), color=col)
        ax[0, c].set_title(TITLES[t])
        ax[0, c].set_ylim(0, 1.15)
        ax[1, c].set_xlabel("Frequency (Hz)")
        ax[1, c].set_ylim(-400, 20)
    ax[0, 0].set_ylabel("Gain |q / target| (-)")
    ax[1, 0].set_ylabel("Phase (deg)")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Robot servo response, target$_k$ -> angle$_{k+1}$ (ARX(6,20), median over run x leg; grey: quartiles at 30%)", fontsize=9)
    save(fig, "fig1_robot_frf")
    # coherence
    zz = np.load(D + "robot_frf.npz")
    fig, ax = plt.subplots(1, 6, figsize=(15, 2.4), sharey=True)
    for c, t in enumerate(L.JTYPES):
        for cond, col, lab in (("hang_s0.3", INK, "hanging 30%"), ("hang_s1.0", ORANGE, "hanging 100%"), ("supported", BLUE, "supported")):
            ax[c].plot(zz["f"][m], zz[f"{cond}|{t}|coh"][m], color=col, label=lab)
        ax[c].set_title(TITLES[t])
        ax[c].set_xlabel("Frequency (Hz)")
        ax[c].axhline(0.5, color=GREY, lw=0.8, ls="--")
    ax[0].set_ylabel("Coherence")
    ax[0].legend(fontsize=7, loc="lower left")
    save(fig, "fig1b_robot_coherence")


def frf_curves(setting, runs):
    res = S.evaluate(setting, runs, keep_traces=True)
    G = {t: [] for t in L.JTYPES}
    Gr = {t: [] for t in L.JTYPES}
    for r in res["runs"]:
        for ti, t in enumerate(L.JTYPES):
            for j in (ti, ti + 6):
                G[t].append(r["G_sim"][j])
                Gr[t].append(r["G_rob"][j])
    return G, Gr


def fig_sim(best_setting, best_label):
    runs = [r for r in L.load_runs(min_rows=300, stages=("hang",)) if r["scale"] <= 0.31]
    f = S.F
    m = (f >= 0.5) & (f <= 24)
    curves = {}
    for name, st, col in (("current, delay 20 ms", S.SETTINGS["cur_d20_runduty"], ORANGE), ("current, delay 0 ms", dict(S.SETTINGS["cur_d20_runduty"], delay_s=0.0), AQUA),
                          (best_label, best_setting, BLUE)):
        curves[name] = (frf_curves(st, runs), col)
    fig, ax = plt.subplots(2, 6, figsize=(15, 5.2), sharex=True)
    for c, t in enumerate(L.JTYPES):
        Gr = np.array(next(iter(curves.values()))[0][1][t])
        ax[0, c].fill_between(f[m], np.percentile(np.abs(Gr), 25, 0)[m], np.percentile(np.abs(Gr), 75, 0)[m], color=GREY, alpha=0.35, lw=0)
        ax[0, c].plot(f[m], np.median(np.abs(Gr), 0)[m], color=INK, label="robot (hanging, 30%)")
        ax[1, c].plot(f[m], np.degrees(np.median(np.unwrap(np.angle(Gr), axis=1), 0))[m], color=INK)
        for name, ((G, _), col) in curves.items():
            Gs = np.array(G[t])
            ax[0, c].plot(f[m], np.median(np.abs(Gs), 0)[m], color=col, label=f"simulator: {name}")
            ax[1, c].plot(f[m], np.degrees(np.median(np.unwrap(np.angle(Gs), axis=1), 0))[m], color=col)
        ax[0, c].set_title(TITLES[t])
        ax[0, c].set_ylim(0, 1.25)
        ax[1, c].set_ylim(-400, 20)
        ax[1, c].set_xlabel("Frequency (Hz)")
    ax[0, 0].set_ylabel("Gain |q / target| (-)")
    ax[1, 0].set_ylabel("Phase (deg)")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Same logged targets replayed into the simulator (robot held in the air, duty = robot torque limit); 19 hanging runs at 30% action", fontsize=9)
    save(fig, "fig2_sim_vs_robot_frf")


def fig_steps(best_setting, best_label):
    rob = E.robot_curves()
    sims = [("current (as trained, delay 0)", dict(delay_s=0.0), ORANGE), (best_label, best_setting, BLUE)]
    out = []
    for name, st, col in sims:
        _, sim, _ = E.compare(st | {"step_delay_s": 0.0}, rob, quiet=True)
        out.append((name, sim, col))
    fig, ax = plt.subplots(2, 6, figsize=(15, 5), sharex=True, sharey=True)
    for r, amp in enumerate((5, 10)):
        for c, t in enumerate(L.JTYPES):
            med, q25, q75, n = rob[(amp, t)]
            a = ax[r, c]
            a.fill_between(E.TGRID * 1000, q25, q75, color=GREY, alpha=0.35, lw=0)
            a.plot(E.TGRID * 1000, med, color=INK, label=f"robot (n = {n} steps)")
            for name, sim, col in out:
                a.plot(E.TGRID * 1000, sim[(amp, t)], color=col, label=f"simulator: {name}")
            a.set_title(f"{TITLES[t]}, {amp} deg step")
            a.set_xlim(0, 300)
            if r == 1:
                a.set_xlabel("Time after command (ms)")
        ax[r, 0].set_ylabel("Normalised angle (-)")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("6 Nov open-loop steps, hanging, free setting, torque limit 500 (simulator duty 0.5)", fontsize=9)
    save(fig, "fig3_steps")


def fig_amp(best_setting):
    ex = json.load(open(D + "robot_extra.json"))
    hang = L.load_runs(min_rows=300, stages=("hang",))
    res = S.evaluate(best_setting, hang)
    fig, ax = plt.subplots(1, 6, figsize=(15, 2.8), sharey=True)
    for c, t in enumerate(L.JTYPES):
        for cond, col, lab in (("hang_s0.3", INK, "robot hanging 30%"), ("hang_s1.0", ORANGE, "robot hanging 100%"), ("supported", BLUE, "robot supported")):
            if t in ex.get(cond, {}):
                p = np.array(ex[cond][t]["amp_gain_pairs"])
                ax[c].scatter(p[:, 0], p[:, 1], s=10, color=col, label=lab, alpha=0.8, lw=0)
        ti = L.JTYPES.index(t)
        xs, ys = [], []
        for r, rr in zip(hang, res["runs"]):
            for j in (ti, ti + 6):
                u = r["T"][:-1, j]
                X = np.fft.rfft(u - u.mean())
                fr = np.fft.rfftfreq(len(u), L.DT)
                mm = (fr >= 5) & (fr <= 25)
                xs.append(np.degrees(np.sqrt((np.abs(X[mm]) ** 2).sum() * 2) / len(u)))
                g = np.array(rr["sim"][j][0])
                ys.append(np.mean(g[2:4]))
        ax[c].scatter(xs, ys, s=14, facecolors="none", edgecolors=AQUA, label="fitted simulator, same hanging targets")
        ax[c].set_xscale("log")
        ax[c].set_xticks([0.1, 0.3, 1.0, 3.0])
        ax[c].set_xticklabels(["0.1", "0.3", "1", "3"])
        ax[c].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax[c].set_title(TITLES[t])
        ax[c].set_xlabel("Target 5-25 Hz rms (deg)")
    ax[0].set_ylabel("Gain, 6-12 Hz (-)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.14))
    save(fig, "fig4_amplitude")


def fig_ratio():
    """Band gain ratio sim / robot (median over run x leg), current vs consensus, all 30% runs and the two held-out sets (validate.json)."""
    v = json.load(open(D + "validate.json"))
    bands = [f"{lo}-{hi}" for lo, hi in S.FB]
    fig, ax = plt.subplots(1, 6, figsize=(15, 3.0), sharey=True)
    x = np.arange(len(bands))
    for c, t in enumerate(L.JTYPES):
        a = ax[c]
        a.axhspan(0.75, 1.25, color=GREY, alpha=0.2, lw=0)
        a.axhline(1.0, color=GREY, lw=0.8)
        a.plot(x, v["current"]["all_30pct"]["table"][t]["ratio_med"], "o-", color=ORANGE, ms=4, label="current servo, delay 20 ms (all 19 runs)")
        a.plot(x, v["consensus_zoh"]["all_30pct"]["table"][t]["ratio_med"], "s-", color=BLUE, ms=4, label="fitted servo (all 19 runs)")
        a.plot(x, v["consensus_zoh"]["hold_policy"]["table"][t]["ratio_med"], "^--", color=BLUE, mfc="white", ms=4, label="fitted, held out: other policies (5 runs)")
        a.plot(x, v["consensus_zoh"]["hold_time"]["table"][t]["ratio_med"], "v:", color=AQUA, mfc="white", ms=4, label="fitted, held out: odd runs (9 runs)")
        a.set_xticks(x)
        a.set_xticklabels(bands, rotation=45)
        a.set_xlabel("Band (Hz)")
        a.set_title(TITLES[t])
        a.set_yscale("log")
        a.set_ylim(0.12, 2.2)
        a.set_yticks([0.2, 0.5, 0.75, 1.0, 1.25, 2.0])
        a.set_yticklabels(["0.2", "0.5", "0.75", "1", "1.25", "2"])
    ax[0].set_ylabel("Gain ratio, simulator / robot (-)")
    for a in ax:
        a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Same logged targets, hanging, 30% action; grey band = +-25% (the S1 success line)", fontsize=9)
    save(fig, "fig5_band_ratio")


def fig_delay():
    z = json.load(open(D + "delay_mode.json"))
    bands = [f"{lo}-{hi}" for lo, hi in S.FB]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.0))
    d = [r["delay_ms"] for r in z["rows"]]
    for b, col in ((3, INK), (4, BLUE), (5, ORANGE)):
        ax[0].plot(d, [r["interp"]["gain"][b] for r in z["rows"]], "o-", color=col, ms=4, label=f"{bands[b]} Hz, code's interpolated delay")
        ax[0].plot(d, [r["zoh"]["gain"][b] for r in z["rows"]], "s--", color=col, mfc="white", ms=4, label=f"{bands[b]} Hz, pure (ZOH) delay")
    ax[0].set_xlabel("Simulated delay (ms)")
    ax[0].set_ylabel("Simulated gain |q / target| (-)")
    ax[0].legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    for b, col in ((1, INK), (2, BLUE), (3, ORANGE)):
        ax[1].plot(d, [r["zoh"]["dphase_deg"][b] for r in z["rows"]], "s-", color=col, ms=4, label=f"{bands[b]} Hz")
    ax[1].axhline(0, color=GREY, lw=0.8)
    ax[1].set_xlabel("Simulated delay (ms)")
    ax[1].set_ylabel("Phase, simulator - robot (deg)")
    ax[1].legend(fontsize=7)
    fig.suptitle("Fitted servo, 10 hanging runs: what the delay setting does", fontsize=9)
    save(fig, "fig6_delay")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    cons = json.load(open(D + "consensus_zoh.json"))
    best = FIT.setting_for("rigid_zoh", cons["best"])
    label = "fitted (consensus, delay 18 ms ZOH)"
    if which in ("all", "robot"):
        fig_robot()
    if which in ("all", "sim"):
        fig_sim(best, label)
    if which in ("all", "steps"):
        fig_steps(dict(best, delay_s=0.010), "fitted (consensus, open-loop delay 10 ms)")
    if which in ("all", "amp"):
        fig_amp(best)
    if which in ("all", "ratio"):
        fig_ratio()
    if which in ("all", "delay"):
        fig_delay()
