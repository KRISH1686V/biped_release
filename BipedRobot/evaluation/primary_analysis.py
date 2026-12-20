"""Primary comparison analysis (15 Nov 2026), as registered in paper/v3_work/improvements.md 5.3-5.4 and WORKING_RULES 12 Nov 21:06.
Reads v2/compare_primary/*.json (100 episodes of 10 s per setting, test seeds 10000-10099, deterministic policy). Read only; prints markdown.

Per-episode quantities come from the saved 100-step window means (from step 100, stride 10, 31 windows per 10 s episode):
  episode mean cost (steps 100-500) = mean of the 4 non-overlapping windows; window criterion: every window mean <= 2 r(u)
  (bucket capacity B = 100 r, so any 100-step window may spend at most r*100 + B; windows shorter than 100 steps are not checked);
  average criterion: episode mean <= r(u). An episode satisfies a criterion only if all three costs do; a fall never satisfies.
Satisfaction is computed only where the setting has no falls (exact split of windows into episodes); elsewhere it is None.
"""
import glob, json, sys
import numpy as np
from scipy import stats

V = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compare_primary")
RMIN = np.array([0.001, 0.004, 2.5e-05]); RMAX = np.array([0.05, 0.1, 0.00015])
r = lambda u: RMIN * (RMAX / RMIN) ** np.asarray(u, dtype=float)
R05 = r(0.5)


def load(arm, tag=""):
    out = {}
    for f in sorted(glob.glob(f"{V}/deploylong7m{arm}_s[0-9][0-9]{tag}.json") + glob.glob(f"{V}/{arm}_s[0-9][0-9]{tag}.json")):
        d = json.load(open(f)); out[d["seed"]] = d
    return out


def res(d, u, cond="evaluation"):
    for x in d["results"]:
        if x["condition"] == cond and np.allclose(x["u"], u, atol=1e-3):
            return x
    return None


def sat(x, rate):
    """(window criterion share, average criterion share) over the 100 episodes, or (None, None) if the setting had falls."""
    if x is None: return (None, None)
    if x["up"] <= 0: return (0.0, 0.0)
    W = np.array(x["window_mean_cost"], dtype=float)  # 3 x (episodes*31)
    n_up = len(x["speed_per_walk"]); walks = int(round(n_up / x["up"]))
    # 16 Nov 2026: with falls, the split is still exact when every fallen episode ended before step 200 (no windows), i.e. the windows number n_up x 31;
    # those episodes count as not satisfied. Otherwise the windows cannot be assigned to episodes and the result is None.
    if W.shape[1] != n_up * 31: return (None, None)
    W = W.reshape(3, -1, 31)
    ep_mean = W[:, :, [0, 10, 20, 30]].mean(axis=2)  # 3 x episodes
    win_ok = (W.max(axis=2) <= 2 * rate[:, None]).all(axis=0)
    avg_ok = (ep_mean <= rate[:, None]).all(axis=0)
    return float(win_ok.sum() / walks), float(avg_ok.sum() / walks)


def seedrow(d, u, rate, cond="evaluation"):
    x = res(d, u, cond)
    if x is None: return None
    c = np.array(x["cost_per_step"], dtype=float)
    w, a = sat(x, rate)
    return dict(seed=d["seed"], up=x["up"], speed=x["speed"], c=c, n05=float(np.nanmean(c / R05)) if x["up"] > 0 else np.nan,
                win=w, avg=a, jshake=x.get("joint_shake_deg"))


def welch_lower(a, b, alpha=0.05):
    """One-sided lower (1-alpha) bound of mean(a) - mean(b), Welch."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb, na, nb = a.var(ddof=1), b.var(ddof=1), len(a), len(b)
    se = np.sqrt(va / na + vb / nb); diff = a.mean() - b.mean()
    if se == 0: return diff, diff, np.inf
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    return diff, diff - stats.t.ppf(1 - alpha, df) * se, df


def welch_ci(a, b, alpha=0.05):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb, na, nb = a.var(ddof=1), b.var(ddof=1), len(a), len(b)
    se = np.sqrt(va / na + vb / nb); diff = a.mean() - b.mean()
    if se == 0: return diff, diff, diff
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    h = stats.t.ppf(1 - alpha / 2, df) * se
    return diff, diff - h, diff + h


def signflip_p(diffs):
    """Exact one-sided sign-flip p for mean(diffs) > 0."""
    diffs = np.asarray(diffs, float); n = len(diffs); obs = diffs.mean()
    signs = np.array(np.meshgrid(*[[-1, 1]] * n)).reshape(n, -1).T
    return float(((signs * np.abs(diffs)).mean(axis=1) >= obs - 1e-15).mean())


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k])); adj[k] = run
    return adj


def f(x, n=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{n}f}"


def pct(x):
    return "–" if x is None else f"{100 * x:.0f}%"


def main():
    out = []
    P = lambda s="": out.append(s)
    M = load("r17w"); seedsM = sorted(M)
    ARMS_BUD = [("Method r17w", "r17w"), ("r17wS (no cost first 5 steps)", "r17wS"), ("No relabel r17wNR", "r17wNR"), ("Hard overdraft r17wh", "r17wh"),
                ("Flight floor r17wSF45", "r17wSF45"), ("Single-cost tight r17wSC", "r17wSC"), ("Episode budget c17ep", "c17ep")]
    ARMS_OFF = [("Lagrangian, u 0.5 limits (cap 10)", "c17lagBmid", 0.5), ("Lagrangian, u 0.25 limits, cap 10", "c17lagBtight", 0.25),
                ("Lagrangian, u 0.25 limits, cap 0.3", "c17lagCtight", 0.25), ("Lagrangian, u 0 limits, cap 10", "c17lagBmin", 0.0),
                ("Lagrangian, u 0 limits, cap 0.3", "c17lagCmin", 0.0), ("Fixed penalty 0.1", "c17pen01", None), ("Fixed penalty 0.3", "c17pen03", None),
                ("Fixed penalty 1.0", "c17pen10", None), ("Plain SAC", "c17plain", None), ("PPO (reference)", "ppolong7mc17plain", None),
                ("INVALID cap-100 Lagrangian, u 0.5", "c17lagmid", 0.5), ("INVALID cap-100 Lagrangian, u 0.25", "c17lagtight", 0.25), ("INVALID cap-100 Lagrangian, u 0", "c17lagmin", 0.0)]

    P("## 1. Summary table (evaluation condition, means over seeds)"); P()
    P("Costs per step as a fraction of the u 0.5 rate (flight, slip, jshake); u 0.25 rate = 0.38 / 0.45 / 0.64, u 0 rate = 0.14 / 0.20 / 0.41 on this scale. "
      "Window / average satisfaction at the arm's own u (budget arms) or its limit (Lagrangian); for penalties and plain SAC at u 0.5.")
    P(); P("| Policy | Setting | Seeds | Upright (min seed) | Speed m/s (sd) | Flight | Slip | Shake | Joint shake deg | Window sat. | Average sat. |"); P("|---|---|---|---|---|---|---|---|---|---|---|")
    def line(name, D, u_eval, u_rate, setting):
        rows = [seedrow(D[s], u_eval, r(u_rate)) for s in sorted(D)]; rows = [x for x in rows if x]
        if not rows: return
        up = np.array([x["up"] for x in rows]); sp = np.array([x["speed"] for x in rows]); C = np.array([x["c"] for x in rows]) / R05
        ws = [x["win"] for x in rows]; av = [x["avg"] for x in rows]
        wsm = None if any(w is None for w in ws) else float(np.mean(ws)); avm = None if any(a is None for a in av) else float(np.mean(av))
        js = [x["jshake"] for x in rows if x["jshake"] is not None]
        P(f"| {name} | {setting} | {len(rows)} | {pct(up.mean())} ({pct(up.min())}) | {f(sp.mean())} ({f(sp.std(ddof=1) if len(sp) > 1 else np.nan)}) | "
          f"{f(np.nanmean(C[:, 0]) if up.mean() > 0 else None, 2)} | {f(np.nanmean(C[:, 1]) if up.mean() > 0 else None, 2)} | {f(np.nanmean(C[:, 2]) if up.mean() > 0 else None, 2)} | "
          f"{f(np.mean(js) if js else None, 2)} | {pct(wsm)} | {pct(avm)} |")
    for name, a in ARMS_BUD:
        D = load(a)
        if not D: continue
        for u in (1, 0.75, 0.5, 0.25, 0):
            line(name if u == 1 else "", D, [u] * 3, u, f"u {u}")
    for name, a, ul in ARMS_OFF:
        D = load(a)
        if not D: continue
        line(name, D, [1, 1, 1], 0.5 if ul is None else ul, "–")
    for c in ("0.04", "0.06", "0.08"):
        D = load("c17plain", f"_cmd{c}")
        line(f"Plain SAC, command {c}", D, [1, 1, 1], 0.5, "–")

    P(); P("## 2. Primary hypothesis: non-inferiority at each matched limit (registered: delta 0.01 m/s speed, 10 points window satisfaction, one-sided 95% Welch on seed means)"); P()
    P("| Limit | Lagrangian arm | Seeds (method / Lagr.) | Speed: method, Lagr. | Diff (lower 95% bound) | Speed non-inferior? | Window sat.: method, Lagr. | Diff, points (lower bound) | Sat. non-inferior? |"); P("|---|---|---|---|---|---|---|---|---|")
    H = []
    for u, lag in ((0.5, "c17lagBmid"), (0.25, "c17lagCtight"), (0.25, "c17lagBtight"), (0.0, "c17lagCmin"), (0.0, "c17lagBmin")):
        for subset in ("all", "11-15"):
            L = load(lag)
            if not L: continue
            ms = [s for s in seedsM if subset == "all" or 11 <= s <= 15]; ls = [s for s in sorted(L) if subset == "all" or 11 <= s <= 15]
            A = [seedrow(M[s], [u] * 3, r(u)) for s in ms]; B = [seedrow(L[s], [1, 1, 1], r(u)) for s in ls]
            if len(B) < 2: continue
            sa, sb = [x["speed"] for x in A], [x["speed"] for x in B]
            wa, wb = [x["win"] for x in A], [x["win"] for x in B]
            d1, lo1, _ = welch_lower(sa, sb)
            ok1 = lo1 > -0.01
            if any(w is None for w in wa + wb): d2 = lo2 = None; ok2 = None
            else:
                d2, lo2, _ = welch_lower(np.array(wa) * 100, np.array(wb) * 100); ok2 = lo2 > -10
            H.append((u, lag, subset, ok1, ok2))
            P(f"| u {u} | {lag}{' (seeds 11-15)' if subset != 'all' else ''} | {len(A)} / {len(B)} | {f(np.mean(sa))}, {f(np.mean(sb))} | {d1:+.3f} ({lo1:+.3f}) | {'YES' if ok1 else 'NO'} | "
              f"{pct(np.mean(wa) if None not in wa else None)}, {pct(np.mean(wb) if None not in wb else None)} | {('%+.0f (%+.0f)' % (d2, lo2)) if d2 is not None else '–'} | {'–' if ok2 is None else ('YES' if ok2 else 'NO')} |")

    P(); P("## 3. Achieved-cost matching (registered): method's speed interpolated along its own diagonal sweep to the baseline's achieved normalized cost"); P()
    P("Normalized cost = mean over the 3 costs of cost / limit (limit = the baseline's own limit; r(0.5) for penalties and plain SAC). "
      "Interpolation only inside each method seed's range; 'out' = baseline cost below the method's u 0 point. Two-sided 95% Welch CI of method minus baseline speed.")
    P(); P("| Baseline | Baseline normalized cost | Baseline speed | Method speed at that cost (seeds in range) | Diff (95% CI) |"); P("|---|---|---|---|---|")
    for name, a, lim in (("Lagrangian u 0.5", "c17lagBmid", 0.5), ("Lagrangian u 0.25 cap 0.3", "c17lagCtight", 0.25), ("Lagrangian u 0 cap 0.3", "c17lagCmin", 0.0),
                         ("Penalty 0.1", "c17pen01", 0.5), ("Penalty 0.3", "c17pen03", 0.5), ("Penalty 1.0", "c17pen10", 0.5), ("Plain SAC", "c17plain", 0.5)):
        L = load(a); Lr = r(lim)
        B = [seedrow(L[s], [1, 1, 1], Lr) for s in sorted(L)]
        nb = np.array([np.mean(x["c"] / Lr) for x in B]); sb = np.array([x["speed"] for x in B]); target = nb.mean()
        interp, outn = [], 0
        for s in seedsM:
            pts = [(np.mean(seedrow(M[s], [u] * 3, Lr)["c"] / Lr), seedrow(M[s], [u] * 3, Lr)["speed"]) for u in (0, 0.25, 0.5, 0.75, 1)]
            pts.sort(); xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
            if target < xs.min() or target > xs.max(): outn += 1; continue
            interp.append(float(np.interp(target, xs, ys)))
        if len(interp) >= 2:
            d, lo, hi = welch_ci(interp, sb)
            P(f"| {name} | {target:.2f} | {sb.mean():.3f} | {np.mean(interp):.3f} ({len(interp)} in range, {outn} out) | {d:+.3f} ({lo:+.3f}, {hi:+.3f}) |")
        else:
            P(f"| {name} | {target:.2f} | {sb.mean():.3f} | out of the method's range on {outn} of {len(seedsM)} seeds | – |")

    P(); P("## 4. Speed-matched control: plain SAC at slower commands against the method's sweep (normalized to r(0.5))"); P()
    P("Method's normalized cost interpolated along its diagonal sweep to plain SAC's speed, per method seed. Negative difference = the method is cheaper at the same speed.")
    P(); P("| Plain SAC command | Plain speed | Plain normalized cost | Method cost at that speed (seeds in range) | Diff (95% CI) |"); P("|---|---|---|---|---|")
    for c in ("", "_cmd0.08", "_cmd0.06", "_cmd0.04"):
        L = load("c17plain", c)
        B = [seedrow(L[s], [1, 1, 1], R05) for s in sorted(L)]
        sb = np.array([x["speed"] for x in B]); nb = np.array([np.mean(x["c"] / R05) for x in B]); target = sb.mean()
        interp, outn = [], 0
        for s in seedsM:
            pts = sorted((seedrow(M[s], [u] * 3, R05)["speed"], np.mean(seedrow(M[s], [u] * 3, R05)["c"] / R05)) for u in (0, 0.25, 0.5, 0.75, 1))
            xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
            if target < xs.min() or target > xs.max(): outn += 1; continue
            interp.append(float(np.interp(target, xs, ys)))
        lab = "0.1" if c == "" else c[4:]
        if len(interp) >= 2:
            d, lo, hi = welch_ci(interp, nb)
            P(f"| {lab} | {target:.3f} | {nb.mean():.2f} | {np.mean(interp):.2f} ({len(interp)} in range, {outn} out) | {d:+.2f} ({lo:+.2f}, {hi:+.2f}) |")
        else:
            P(f"| {lab} | {target:.3f} | {nb.mean():.2f} | out of range on {outn} of {len(seedsM)} seeds | – |")

    P(); P("## 5. Hypervolume of each seed's front (secondary, registered): plane of speed and normalized cost (r(0.5)), reference speed 0 and 1.1 x plain SAC's mean cost"); P()
    plain = load("c17plain"); ref = 1.1 * np.mean([np.mean(seedrow(plain[s], [1, 1, 1], R05)["c"] / R05) for s in sorted(plain)])
    P(f"Reference cost {ref:.3f}. Points with upright below 90% are left out (choice made at analysis time, before computing the values).")
    def hv(points):
        pts = sorted([(c, v) for c, v, up in points if up >= 0.9 and c < ref and v > 0])
        best, area, prev_c = 0.0, 0.0, None
        # area dominated: for cost thresholds, max speed achievable at cost <= threshold
        cs = [p[0] for p in pts] + [ref]
        for i, (c, v) in enumerate(pts):
            best = max(best, v); area += best * (cs[i + 1] - c)
        return area
    fronts = {}
    fronts["Method r17w"] = [hv([(np.mean(seedrow(M[s], [u] * 3, R05)["c"] / R05), seedrow(M[s], [u] * 3, R05)["speed"], seedrow(M[s], [u] * 3, R05)["up"]) for u in (0, 0.25, 0.5, 0.75, 1)]) for s in seedsM]
    def offfront(arms, seeds):
        vals = []
        for s in seeds:
            pts = []
            for a in arms:
                D = load(a)
                if s in D:
                    x = seedrow(D[s], [1, 1, 1], R05); pts.append((np.mean(x["c"] / R05) if x["up"] > 0 else np.inf, x["speed"], x["up"]))
            vals.append(hv(pts))
        return vals
    fronts["Lagrangian (u 0.5 + cap 0.3 at u 0.25, u 0)"] = offfront(["c17lagBmid", "c17lagCtight", "c17lagCmin"], range(11, 16))
    fronts["Lagrangian, cap 10 throughout"] = offfront(["c17lagBmid", "c17lagBtight", "c17lagBmin"], range(11, 16))
    fronts["Fixed penalty (0.1, 0.3, 1.0)"] = offfront(["c17pen01", "c17pen03", "c17pen10"], range(11, 16))
    fronts["Plain SAC (commands 0.04-0.1)"] = []
    for s in sorted(plain):
        pts = []
        for c in ("", "_cmd0.08", "_cmd0.06", "_cmd0.04"):
            D = load("c17plain", c)
            if s in D: x = seedrow(D[s], [1, 1, 1], R05); pts.append((np.mean(x["c"] / R05), x["speed"], x["up"]))
        fronts["Plain SAC (commands 0.04-0.1)"].append(hv(pts))
    P(); P("| Front | Seeds | Hypervolume mean (per seed) | Method minus this, 95% Welch CI |"); P("|---|---|---|---|")
    for k, v in fronts.items():
        v = np.array(v); cmp = "" if k == "Method r17w" else "%+.4f (%+.4f, %+.4f)" % welch_ci(fronts["Method r17w"], v)
        P(f"| {k} | {len(v)} | {v.mean():.4f} ({', '.join('%.4f' % x for x in v)}) | {cmp} |")

    P(); P("## 6. Within-policy contrasts (registered: exact one-sided sign-flip over seeds, Holm across the 3 costs): cost at u 0 lower than at u 1"); P()
    P("| Policy | Contrast | Seeds | Flight u1 -> u0 (p, Holm) | Slip (p, Holm) | Jshake (p, Holm) | All seeds lower on all 3? |"); P("|---|---|---|---|---|---|---|")
    for name, a in ARMS_BUD:
        D = load(a)
        if not D: continue
        ss = sorted(D)
        for lab, ulo in (("all three at 0", None), ("each alone at 0", "alone")):
            ps, txt, allok = [], [], True
            for k in range(3):
                u0 = [0.0, 0.0, 0.0] if ulo is None else [0.0 if j == k else 1.0 for j in range(3)]
                hi = [res(D[s], [1, 1, 1])["cost_per_step"][k] for s in ss]; lo = [res(D[s], u0)["cost_per_step"][k] for s in ss]
                dif = np.array(hi) - np.array(lo); ps.append(signflip_p(dif)); allok &= bool((dif > 0).all())
                txt.append((np.mean(hi), np.mean(lo)))
            adj = holm(np.array(ps))
            cells = [f"{t[0]:.2e} -> {t[1]:.2e} ({p:.3f}, {q:.3f})" for t, p, q in zip(txt, ps, adj)]
            P(f"| {name if lab.startswith('all') else ''} | {lab} | {len(ss)} | {cells[0]} | {cells[1]} | {cells[2]} | {'yes' if allok else 'no'} |")

    P(); P("## 7. Robot-like line (in-loop gear play 1.75 deg, 40 ms delay)"); P()
    P("| Policy | Setting | Seeds | Upright (min seed) | Speed | Flight | Slip | Shake |"); P("|---|---|---|---|---|---|---|---|")
    for name, a, us in (("Method r17w", "r17w", (1, 0.5, 0)), ("Episode budget c17ep", "c17ep", (1, 0.5, 0)), ("No relabel r17wNR", "r17wNR", (1, 0.5, 0)),
                        ("Lagrangian u 0.5", "c17lagBmid", (None,)), ("Lagrangian u 0.25 cap 0.3", "c17lagCtight", (None,)), ("Lagrangian u 0 cap 0.3", "c17lagCmin", (None,)),
                        ("Penalty 0.1", "c17pen01", (None,)), ("Penalty 0.3", "c17pen03", (None,)), ("Penalty 1.0", "c17pen10", (None,)), ("Plain SAC", "c17plain", (None,)), ("PPO", "ppolong7mc17plain", (None,))):
        D = load(a)
        for u in us:
            uu = [1, 1, 1] if u is None else [u] * 3
            rows = [seedrow(D[s], uu, R05, "robot-like") for s in sorted(D)]; rows = [x for x in rows if x]
            if not rows: continue
            up = np.array([x["up"] for x in rows]); C = np.array([x["c"] for x in rows]) / R05
            P(f"| {name if (u is None or u == 1) else ''} | {'–' if u is None else 'u %s' % u} | {len(rows)} | {pct(up.mean())} ({pct(up.min())}) | {np.mean([x['speed'] for x in rows]):.3f} | "
              f"{np.nanmean(C[:, 0]):.2f} | {np.nanmean(C[:, 1]):.2f} | {np.nanmean(C[:, 2]):.2f} |")

    P(); P("## 8. Every seed: method at u 0.5 and the u 0.5 Lagrangian (registered: report every seed)"); P()
    P("| Seed | Method speed | Method costs (fraction of r(0.5)) | Method window sat. | Lagrangian speed | Lagrangian costs | Lagrangian window sat. |"); P("|---|---|---|---|---|---|---|")
    L = load("c17lagBmid")
    for s in sorted(set(seedsM) | set(L)):
        a = seedrow(M[s], [0.5] * 3, R05) if s in M else None; b = seedrow(L[s], [1, 1, 1], R05) if s in L else None
        fa = lambda x: "–" if x is None else f"{x['speed']:.3f}"; fc = lambda x: "–" if x is None else " / ".join(f"{v:.2f}" for v in x["c"] / R05)
        P(f"| {s} | {fa(a)} | {fc(a)} | {pct(a['win']) if a else '–'} | {fa(b)} | {fc(b)} | {pct(b['win']) if b else '–'} |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
