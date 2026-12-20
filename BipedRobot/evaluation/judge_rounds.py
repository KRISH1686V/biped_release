"""Score seeds against the ROUND 28 rules plus ROUND 29's G1 / G2. Run from v2/. Args: ARM:SEED ..."""
import json, re, glob, sys
def judge(arm, s):
    H = json.load(open(f'heading/{arm}_s{s}.json'))['settings']
    G = json.load(open(f'gaitcheck/{arm}_s{s}_robot.json'))
    D = json.load(open(f'dial/{arm}_s{s}.json'))['settings']
    rl = json.load(open(f'compare_r18bH/logs/check_{arm}_s{s}.json'))
    ev = open(f'compare_r18bH/logs/eval_{arm}_s{s}.log').read()
    harsh = {m.group(1): float(m.group(2)) for m in re.finditer(r'robot-like u=\[([\d.]+), [\d., ]+\]: up ([\d.]+)', ev)}
    rs = open(f'robotset/{arm}_s{s}.log').read().strip().splitlines()[-1]
    rsn = int(re.search(r"'u0': (\d+)", rs).group(1))
    gl = open(f'gaitlim/{arm}_s{s}.txt').read()
    sps = {m.group(1): float(m.group(2)) for m in re.finditer(r'u ([\d.]+): .*?([\d.]+) steps/s', gl)}
    o = {}
    o['F1 strict >=7/7/9'] = (f"{D['u1']['upright']}/{D['u0.5']['upright']}/{D['u0']['upright']}", D['u1']['upright'] >= 7 and D['u0.5']['upright'] >= 7 and D['u0']['upright'] >= 9)
    med = [H[u]['median_abs_heading_20s'] for u in ('u1', 'u0.5', 'u0')]
    o['H1 heading <=15'] = ('/'.join(f'{m:.1f}' for m in med), max(med) <= 15)
    ups = [round(H[u]['upright'] * 10) for u in ('u1', 'u0.5', 'u0')]; f1 = H['u1']['mean_forward_20s']
    o['H3 up>=9, >=1.6 m'] = (f"{'/'.join(map(str, ups))} rl {rl['up']} {f1:.2f} m", min(ups) >= 9 and rl['up'] >= 9 and f1 >= 1.6)
    sw = H['switch_1_to_0']['walks']; low = sum(w['cmd_shake'][1] < w['cmd_shake'][0] for w in sw)
    o['H4 shake lower 1->0'] = (f"{low}/{len(sw)}", low > len(sw) / 2)
    o['H5 harsh >=85%'] = (f"{harsh['1.0']:.2f}/{harsh['0.5']:.2f}", harsh['1.0'] >= 0.85 and harsh['0.5'] >= 0.85)
    si = [G[u]['si_stride'] for u in ('u1', 'u0')]
    o['S3 symmetry <=5%'] = ('/'.join(f'{x:.1f}' for x in si), max(si) <= 5)
    p1 = [G[u]['foot_gap_p1_mm'] for u in ('u1', 'u0')]
    o["S1' gap p1 >=80"] = ('/'.join(f'{x:.1f}' for x in p1), min(p1) >= 80)
    o['S4 robotset >=9'] = (str(rsn), rsn >= 9)
    o['G1 shake u1 <=0.8'] = (f"{G['u1']['cmd_shake_mean']:.2f}", G['u1']['cmd_shake_mean'] <= 0.8)
    o['G2 steps/s 1.6-2.6'] = (f"{sps.get('1', float('nan')):.2f}/{sps.get('0', float('nan')):.2f}", all(1.6 <= sps.get(k, 0) <= 2.6 for k in ('1', '0')))
    lim = re.findall(r'u ([\d.]+): up (\d+)/10.*-> (WITHIN|OUTSIDE)', gl)  # ROUND 30 (28 Nov): the owner's full 8 Nov limits on gait_limits' walks, all u
    o['L1 8Nov limits all u'] = (' '.join(f"{'W' if w == 'WITHIN' else 'O'}{up}" for _, up, w in lim), len(lim) == 3 and all(w == 'WITHIN' for _, _, w in lim))
    st = [round((G[u]['sides']['right']['stride_m'] + G[u]['sides']['left']['stride_m']) / 2 * 1000) for u in ('u1', 'u0')]
    o['(info) stride mm'] = ('/'.join(map(str, st)), None)
    return o
res = {}
for x in sys.argv[1:]:
    a, s = x.split(':'); res[x] = judge(a, int(s))
keys = list(next(iter(res.values())).keys())
print(f"{'rule':22s}" + ''.join(f"{x.replace('r18bGRcapsft',''):>20s}" for x in res))
for k in keys:
    row = f"{k:22s}"
    for x in res:
        v, ok = res[x][k]; row += f"{(v + (' ✓' if ok else (' ✗' if ok is False else ''))):>20s}"
    print(row)
print('passes all:', [x for x in res if all(ok for v, ok in res[x].values() if ok is not None)])
