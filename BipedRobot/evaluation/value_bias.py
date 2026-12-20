"""17 Nov 2026 (WORKING_RULES 17 Nov): does hindsight relabeling bias the critic? For one trained policy and budget u, runs walks under the training conditions
(the resolved config: full realism, pushes as trained), deterministic actor, and compares the critic's Q(s, a, g) (twin mean, privileged input as in training)
with the realized discounted return of the env's own (gated) reward, bootstrapped at truncation with Q(s_T, pi(s_T)) and 0 after a fall.
Reports mean (Q - G) and mean G over steps 0-399 per u. SAC's soft Q includes an entropy bonus and the critic was trained for the stochastic online actor,
so the absolute gap is not a pure relabeling bias; the comparison across u (same policy, same critic) is the quantity of interest.
Usage: value_bias.py ARM SEED WALKS U [U ...]   (U like 1,1,1). Writes compare_vbias/ARM_sSEED.json."""
import copy, json, os, sys
import numpy as np, torch
V = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, V)
from BipedRobot.evaluation_suite_v2 import load_env_config
from BipedRobot.fast.collector import env_class, flatten_obs
from BipedRobot.fast.nets import Critic, actor_from_checkpoint
torch.set_num_threads(1)
arm, seed, walks = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); US = [[float(x) for x in u.split(",")] for u in sys.argv[4:]]
N = f"fast_{arm}_20261102_seed{seed}"; state = torch.load(f"{R}/checkpoints/{N}/seed_{seed}/sb3_her_final.pt", map_location="cpu")
actor = actor_from_checkpoint(state); critic = Critic(state["obs_dim"] + state["priv_dim"], state["act_dim"], layer_norm=state["layer_norm"]); critic.load_state_dict(state["critic"]); critic.eval()
cfg = copy.deepcopy(load_env_config(f"{R}/runs/{N}/seed_{seed}/resolved_config.yaml")); cfg["max_episode_steps"] = 500
gamma = float(cfg.get("sac", {}).get("gamma", 0.99))
env = env_class(cfg)(config=cfg)
out = dict(arm=arm, seed=seed, walks=walks, gamma=gamma, realism=cfg.get("realism"), push=cfg.get("push_enabled"), results=[])


@torch.no_grad()
def q(o, p, a):
    return float(torch.stack(critic(torch.cat((torch.as_tensor(o)[None], torch.as_tensor(p, dtype=torch.float32)[None]), 1), torch.as_tensor(a)[None])).mean())


for u in US:
    gaps, Gs, Qs, falls = [], [], [], 0
    for w in range(walks):
        obs, _ = env.reset(seed=40000 + w, options={"desired_goal": np.array([0.1, 0, 0, *u], np.float32)})
        Q, Rw = [], []; fell = False
        for t in range(500):
            o = flatten_obs(obs).astype(np.float32); p = env.privileged().copy()
            with torch.no_grad(): a = actor.deterministic(torch.as_tensor(o)[None])[0].numpy()
            Q.append(q(o, p, a))
            obs, r, term, trunc, info = env.step(a); Rw.append(float(r))
            if term: fell = True; break
            if trunc: break
        if fell: boot = 0.0; falls += 1
        else:
            o = flatten_obs(obs).astype(np.float32); p = env.privileged().copy()
            with torch.no_grad(): a = actor.deterministic(torch.as_tensor(o)[None])[0].numpy()
            boot = q(o, p, a)
        G = np.zeros(len(Rw)); nxt = boot
        for t in range(len(Rw) - 1, -1, -1): nxt = Rw[t] + gamma * nxt; G[t] = nxt
        k = min(400, len(Rw)); gaps += list(np.array(Q[:k]) - G[:k]); Gs += list(G[:k]); Qs += list(Q[:k])
    out["results"].append(dict(u=u, falls=falls, mean_gap=float(np.mean(gaps)), mean_G=float(np.mean(Gs)), mean_Q=float(np.mean(Qs)), rel_gap=float(np.mean(gaps) / np.mean(np.abs(Gs)))))
    print(arm, seed, u, out["results"][-1], flush=True)
os.makedirs(f"{V}/compare_vbias", exist_ok=True); json.dump(out, open(f"{V}/compare_vbias/{arm}_s{seed}.json", "w"), indent=1)
