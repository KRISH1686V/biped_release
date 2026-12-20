"""Figure: budget steering across 23 test conditions (GEN and GEN2, 27 Nov 2026). Per condition, the mean change of each cost from u = 1 to u = 0 over
ten seeds of the method; marker shape and colour name the cost; grey rows: the walk did not hold (under 90% upright at either u); 'no flight': flight
never occurred at either u. Data: v2/general/summary.json and summary_gen2.json. Writes figures_v4/fig_general_v4.pdf and .png."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

G = "../../BipedRobot/evaluation/general"
R = {**json.load(open(f"{G}/summary.json"))["rows"], **json.load(open(f"{G}/summary_gen2.json"))["rows"]}
order = [("As evaluated", "base"), ("Command 0.06 m/s", "v06"), ("Command 0.08 m/s", "v08"), ("Command 0.12 m/s", "v12"), ("Command 0.14 m/s", "v14"),
         ("Friction ×0.25", "fric025"), ("Friction ×0.15", "fric015"), ("Friction ×1.0", "fric100"), ("Mass ×1.20", "mass120"), ("Mass ×1.35", "mass135"),
         ("Pushes", "push"), ("Bumps 5 mm", "rough5"), ("Bumps 10 mm", "rough10"), ("Elliptic cones", "elliptic"), ("Softer contact", "soft"),
         ("Stiffer contact", "stiff"), ("Euler integrator", "euler"), ("Slope 2° up", "up2"), ("Slope 2° down", "down2"), ("Slope 2° sideways", "side2"),
         ("Slope 4° up", "up4"), ("Slope 4° down", "down4"), ("Slope 4° sideways", "side4")]
COST = [("flight", "#1f5fa8", "o"), ("slip", "#c8641b", "s"), ("joint shake", "#4a4a4a", "^")]
plt.rcParams.update({"font.size": 8})
fig, ax = plt.subplots(figsize=(7.0, 4.6))
for i, (label, key) in enumerate(order):
    r = R[key]; y = len(order) - 1 - i
    holds = r["upright_u1"] >= 0.9 and r["upright_u0"] >= 0.9
    if not holds:
        ax.axhspan(y - 0.5, y + 0.5, color="#e6e6e6", zorder=0)
    for j, (name, col, mk) in enumerate(COST):
        if r["n_pairs"] == 0 or (r["mean_change"][j] != r["mean_change"][j]):
            if j == 0: ax.text(-88, y, "no flight", va="center", ha="left", fontsize=6.5, color=col)
            continue
        v = 100 * r["mean_change"][j]
        ax.plot(v, y, mk, color=col, ms=5, mfc=col if holds else "white", zorder=3, label=name if i == 0 else None)
    ax.text(5, y, f"up {100 * r['upright_u1']:.0f}/{100 * r['upright_u0']:.0f}%", va="center", fontsize=6.5, color="#333333" if holds else "#a00000")
ax.set_yticks(range(len(order))); ax.set_yticklabels([l for l, _ in order][::-1])
ax.axvline(0, color="#888888", lw=0.8); ax.set_xlim(-90, 22); ax.grid(axis="x", alpha=0.3, lw=0.5)
ax.set_xlabel("change in cost from knob u = 1 to u = 0 (%, mean over 10 seeds)")
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, ncol=3, fontsize=7.5)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.4)
fig.savefig("figures_v4/fig_general_v4.pdf"); fig.savefig("figures_v4/fig_general_v4.png", dpi=170); print("written")
