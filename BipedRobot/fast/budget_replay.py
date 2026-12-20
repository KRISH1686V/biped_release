"""GPU replay for token-bucket budgets. Relabels the command and the budget together and recomputes bucket levels exactly.

PROVISIONAL: see budget_env.py. Relabeled budgets per cost: keep the episode's budget (p_keep), the mean cost actually spent up to the
future step (p_achieved), or a fresh draw from the prior. Levels use the closed form of the bucket:
    F(k) = S(k) - r * k,   d(t) = F(t) - min[k <= t] F(k),   b(t) = B - d(t)
where S(k) is the episode's cumulative cost before step k. Static shapes and no data-dependent Python, so it can be graph-captured.
With budget["window_steps"] = W the minimum looks back at most W steps, as in budget_env.py. With budget["mode"] = "episode" the deficit is S(t) and the capacity r * L.

budget["lagrange"] is the dual-ascent comparison: fixed cost limits instead of budgets as goals. Every sampled reward pays lambda * cost, and dual_step raises or lowers lambda
from the costs the policy is spending. Use it with budgets switched off (rates above any possible cost), so only the command is relabeled.
"""
from __future__ import annotations

import numpy as np
import torch

from BipedRobot.fast.replay import GpuHerReplay, RewardConfig, relabel_reward


class BudgetHerReplay(GpuHerReplay):
    N_SCALARS = 10  # reward, done, r_smooth, r_gait_move, r_gait_still, r_flight, fell, cost x 3

    def __init__(self, capacity: int, n_envs: int, batch_size: int, n_sampled_goal: int, obs_dim: int, act_dim: int, reward_cfg: RewardConfig,
                 device: torch.device, budget: dict, max_episode_steps: int = 500, priv_dim: int = 0, mirror: dict | None = None, relabel_keep: tuple = ()):
        # relabel_keep (her.relabel_dims, 6 Nov 2026): velocity-goal dims [vx, vy, wz] that keep the stored command instead of the future achieved one
        self.keep_cmd = torch.tensor([i in relabel_keep for i in range(3)], device=device) if relabel_keep else None
        self.n_cost = len(budget.get("costs", ("flight", "slip", "torque")))
        self.straight_ungated = bool(budget.get("straight_ungated"))  # as budget_env.py: one more scalar, the paid straight reward, kept out of the gate
        self.N_SCALARS = 7 + self.n_cost + (1 if self.straight_ungated else 0)  # before the base class sizes rows from it
        super().__init__(capacity, n_envs, batch_size, n_sampled_goal, obs_dim, act_dim, reward_cfg, device, achieved_slice=(0, 3), desired_slice=(3, 6 + self.n_cost), priv_dim=priv_dim, mirror=mirror)
        self.rate_min = torch.tensor(budget["rate_min"], dtype=torch.float64, device=device)
        self.rate_max = torch.tensor(budget["rate_max"], dtype=torch.float64, device=device)
        self.burst = float(budget["burst_steps"])
        self.p_keep = float(budget["p_keep"])
        self.p_achieved = float(budget["p_achieved"])
        self.alive_bonus = float(budget.get("alive_bonus", 0.0))
        self.p_corner = float(budget.get("p_corner", 0.0))  # as budget_env.py: prior draws that tighten one cost only
        self.cap_floor = torch.as_tensor(np.asarray(budget.get("capacity_floor", [0.0] * self.n_cost), dtype=np.float64), device=device)  # as budget_env.py
        self.soft_overdraft = budget.get("overdraft", "hard") == "soft"  # as budget_env.py: scale, do not zero, the task reward while overdrawn
        self.u_floor = torch.full((), float(budget.get("u_low", 0.0)), dtype=torch.float64, device=device)  # prior draws from [u_floor, 1]; u_low as budget_env.py
        self.L = int(max_episode_steps)
        self.i_cost = self.i_rew + 7
        self.i_straight = self.i_rew + 7 + self.n_cost if self.straight_ungated else None
        self.i_level = obs_dim - self.n_cost
        self.cum = torch.zeros((self.rows * n_envs, self.n_cost), dtype=torch.float64, device=device)
        self._cum_np = np.zeros((n_envs, self.n_cost), dtype=np.float64)
        self._cum_row = torch.zeros((n_envs, self.n_cost), dtype=torch.float64, device=device)
        self.steps_L = torch.arange(self.L, device=device)
        self.steps_f = self.steps_L.to(torch.float64)
        self.window = budget.get("window_steps")
        self.steps_back = torch.arange(int(self.window) + 1, device=device) if self.window else None
        self.episode_budget = budget.get("mode", "bucket") == "episode"
        self.span = float(self.L) if self.episode_budget else self.burst
        self.lagrange = budget.get("lagrange")
        if self.lagrange:
            self.lam = torch.full((self.n_cost,), float(self.lagrange.get("init", 0.0)), dtype=torch.float32, device=device)
            self._lam_np = np.full(self.n_cost, float(self.lagrange.get("init", 0.0)))
            self._limit = np.asarray(self.lagrange["limit"] if not self.lagrange.get("conditioned") else self.lagrange.get("limit", budget["rate_max"]), dtype=np.float64)
            # lagrange.normalize (11 Nov 2026, default off): each cost is paid per unit of its own limit, lambda * cost / limit, so costs of very different
            # sizes (flight about 1e-3 a step, joint shake about 3e-5) get multipliers of the same order. With lr 0 it is a fixed penalty of init per limit.
            self.lag_scale = torch.as_tensor(1.0 / self._limit if self.lagrange.get("normalize") else np.ones(self.n_cost), dtype=torch.float32, device=device)
        # lagrange.conditioned (15 Nov 2026, default off): the limit-conditioned Lagrangian. Budgets are drawn, shown and relabeled exactly as for the method,
        # but no bucket acts: each step pays lambda(u) x cost / r(u), with r(u) the episode's own rate (its limit) and lambda(u) piecewise linear in u
        # over lagrange.bins centres from u_low to 1, one table column per cost, learned by dual ascent (dual_accumulate / dual_step_conditioned).
        # Bucket levels are held at 1 (no bucket), and relabeled rewards are never overdrawn. Needs lagrange.normalize; lagrange.limit is not used.
        self.conditioned = bool(self.lagrange and self.lagrange.get("conditioned", False))
        if self.conditioned:
            if not self.lagrange.get("normalize"):
                raise ValueError("lagrange.conditioned pays lambda x cost / r(u): set lagrange.normalize")
            K = int(self.lagrange.get("bins", 6))
            if K < 2:
                raise ValueError("lagrange.bins must be at least 2")
            self.lam_u0, self.lam_du = float(budget.get("u_low", 0.0)), (1.0 - float(budget.get("u_low", 0.0))) / (K - 1)
            self.lam_tab = torch.full((K, self.n_cost), float(self.lagrange.get("init", 0.0)), dtype=torch.float32, device=device)
            self._lam_tab_np = np.full((K, self.n_cost), float(self.lagrange.get("init", 0.0)))
            self._dual_wv, self._dual_w = np.zeros((K, self.n_cost)), np.zeros((K, self.n_cost))
            self._ncost_sum, self._ncost_n = np.zeros(self.n_cost), 0
            self._rmin_np, self._rmax_np = np.asarray(budget["rate_min"], dtype=np.float64), np.asarray(budget["rate_max"], dtype=np.float64)
            self.lam = torch.zeros(self.n_cost, dtype=torch.float32, device=device)  # unused in this mode, kept for code that reads it
            self._lam_np = self._lam_tab_np.mean(axis=0)
        self._init_cat(budget, device)

    def _init_cat(self, budget: dict, device) -> None:
        """token_budget.cat (18 Nov 2026, default off): constraints as terminations (Chane-Sane et al., IROS 2024, arXiv 2403.18765, eqs. 6-7 and
        Algorithm 1), adapted to the window budget for comparison. No reward gate. Each sample's window overdraft c_k = d_k(t+1)/B_k - 1 becomes a
        termination probability delta = max_k p_max clip(c_k^+ / c_k^max, 0, 1), with c_k^max an EMA (tau_c) of the batch maximum of c_k^+; then
        reward - delta max(reward, 0) and done <- 1 - (1 - done)(1 - delta), as rewards x (1 - delta) and dones <- delta in the paper (which
        assumes positive rewards; here smoothness terms can make them negative, so only the positive part is scaled). p_max ramps from
        p_max_start to p_max_end over training (set_cat_progress; the paper's soft constraints go 0.05 -> 0.25). Rows that end in a fall keep their
        reward and done. All state is tensors updated in place, so a captured CUDA graph sees it."""
        self.cat = budget.get("cat")
        if not self.cat:
            return
        if not (self.window or self.episode_budget):
            raise ValueError("token_budget.cat needs window_steps or mode episode")
        if self.lagrange:
            raise ValueError("token_budget.cat and lagrange are separate methods")
        self.cat_p0, self.cat_p1 = float(self.cat.get("p_max_start", 0.05)), float(self.cat.get("p_max_end", 0.25))
        self.cat_tau = float(self.cat.get("tau_c", 0.95))
        self.cat_pmax = torch.full((1,), self.cat_p0, dtype=torch.float32, device=device)
        self.cat_cmax = torch.full((self.n_cost,), 1e-12, dtype=torch.float64, device=device)
        self.cat_last_delta = torch.zeros(self.batch_size, dtype=torch.float32, device=device)

    def set_cat_progress(self, frac: float) -> None:
        """CaT: p_max for the current share of training, in place."""
        self.cat_pmax.fill_(self.cat_p0 + (self.cat_p1 - self.cat_p0) * min(1.0, max(0.0, float(frac))))

    def _hat(self, u: np.ndarray) -> tuple:
        """Linear-interpolation weights of u (any shape) on the bin centres: lower index and the weight of the upper one."""
        K = self._lam_tab_np.shape[0]
        p = np.clip((u - self.lam_u0) / self.lam_du, 0.0, K - 1)
        i0 = np.minimum(np.floor(p).astype(np.int64), K - 2)
        return i0, p - i0

    def lam_at(self, u: torch.Tensor) -> torch.Tensor:
        """lambda(u) per cost for u of shape (N, n_cost); static shapes, so it can be graph-captured."""
        K = self.lam_tab.shape[0]
        p = ((u - self.lam_u0) / self.lam_du).clamp(0.0, K - 1)
        i0 = p.floor().long().clamp(0, K - 2)
        frac = p - i0.to(p.dtype)
        col = torch.arange(self.n_cost, device=u.device).expand_as(i0)
        return self.lam_tab[i0, col] * (1.0 - frac) + self.lam_tab[i0 + 1, col] * frac

    def lam_at_np(self, u: np.ndarray) -> np.ndarray:
        i0, w = self._hat(np.asarray(u, dtype=np.float64))
        col = np.broadcast_to(np.arange(self.n_cost), i0.shape)
        return self._lam_tab_np[i0, col] * (1.0 - w) + self._lam_tab_np[i0 + 1, col] * w

    def dual_accumulate(self, u: np.ndarray, cost: np.ndarray) -> None:
        """Collect one control step of every env: u and cost of shape (n_envs, n_cost). Each step's normalized excess cost / r(u) - 1 goes to the two
        nearest bins with its interpolation weights."""
        u = np.asarray(u, dtype=np.float64)
        rate = self._rmin_np * (self._rmax_np / self._rmin_np) ** u
        nc = np.asarray(cost, dtype=np.float64) / rate
        self._ncost_sum += nc.sum(axis=0)
        self._ncost_n += len(nc)
        i0, w = self._hat(u)
        col = np.broadcast_to(np.arange(self.n_cost), i0.shape)
        np.add.at(self._dual_wv, (i0, col), (1.0 - w) * (nc - 1.0))
        np.add.at(self._dual_w, (i0, col), 1.0 - w)
        np.add.at(self._dual_wv, (i0 + 1, col), w * (nc - 1.0))
        np.add.at(self._dual_w, (i0 + 1, col), w)

    def dual_reset(self) -> None:
        self._dual_wv[:], self._dual_w[:] = 0.0, 0.0

    def dual_step_conditioned(self, min_weight: float = 20.0) -> np.ndarray:
        """One dual ascent step per bin and cost on the mean normalized excess collected since the last step; bins with less than min_weight of
        steps keep their value. Returns the table (bins, n_cost)."""
        c = self.lagrange
        seen = self._dual_w >= min_weight
        step = np.where(seen, self._dual_wv / np.maximum(self._dual_w, 1e-12), 0.0)
        self._lam_tab_np = np.clip(self._lam_tab_np + float(c["lr"]) * step, 0.0, float(c.get("max", 100.0)))
        self.lam_tab.copy_(torch.as_tensor(self._lam_tab_np, dtype=torch.float32, device=self.device))
        self._lam_np = self._lam_tab_np.mean(axis=0)
        self.dual_reset()
        return self._lam_tab_np.copy()

    def read_ncost(self) -> np.ndarray:
        """Mean cost / r(u) per cost since the last read, then reset (training-curve logging)."""
        out = self._ncost_sum / max(self._ncost_n, 1)
        self._ncost_sum, self._ncost_n = np.zeros(self.n_cost), 0
        return out

    def dual_step(self, mean_cost: np.ndarray) -> np.ndarray:
        """Dual ascent on the cost limits, scaled by each limit so that one step size fits all three costs."""
        c = self.lagrange
        if c.get("pid"):
            return self._pid_step(mean_cost)
        self._lam_np = np.clip(self._lam_np + float(c["lr"]) * (mean_cost - self._limit) / self._limit, 0.0, float(c.get("max", 100.0)))
        self.lam.copy_(torch.as_tensor(self._lam_np, dtype=torch.float32, device=self.device))
        return self._lam_np.copy()

    def _pid_step(self, mean_cost: np.ndarray) -> np.ndarray:
        """token_budget.lagrange.pid (21 Nov 2026, default off): the PID Lagrangian of Stooke, Achiam and Abbeel (ICML 2020) as OmniSafe implements it
        (omnisafe/common/pid_lagrange.py, pid_update), per cost, on the cost per unit of its own limit: error e = J / limit - 1;
        integral I = max(0, I + ki e); proportional term on an EMA of e (ema_p); derivative max(0, D - D_delayed) on an EMA of J / limit (ema_d)
        taken d_delay updates earlier; lambda = max(0, kp EMA(e) + I + kd derivative). With sum_norm (OmniSafe's default) lambda has no upper cap and
        sample() divides each reward by (1 + sum of lambda)."""
        g = self.lagrange["pid"]
        if not hasattr(self, "_pid_i"):
            n = self.n_cost
            self._pid_i = np.full(n, float(self.lagrange.get("init", 0.0)))
            self._pid_dp, self._pid_cd = np.zeros(n), np.zeros(n)
            self._pid_cds = [np.zeros(n)]
        j = np.asarray(mean_cost, dtype=np.float64) / self._limit
        e = j - 1.0
        self._pid_i = np.maximum(0.0, self._pid_i + float(g["ki"]) * e)
        ap, ad = float(g.get("ema_p", 0.95)), float(g.get("ema_d", 0.95))
        self._pid_dp = ap * self._pid_dp + (1.0 - ap) * e
        self._pid_cd = ad * self._pid_cd + (1.0 - ad) * j
        d = np.maximum(0.0, self._pid_cd - self._pid_cds[0])
        lam = np.maximum(0.0, float(g["kp"]) * self._pid_dp + self._pid_i + float(g["kd"]) * d)
        if not g.get("sum_norm", True):
            lam = np.minimum(lam, float(self.lagrange.get("max", 100.0)))
        self._pid_cds.append(self._pid_cd.copy())
        if len(self._pid_cds) > int(g.get("d_delay", 10)):
            self._pid_cds.pop(0)
        self._lam_np = lam
        self.lam.copy_(torch.as_tensor(self._lam_np, dtype=torch.float32, device=self.device))
        return self._lam_np.copy()

    def set_budget_floor(self, floor: float) -> None:
        """Budget curriculum: prior draws come from [floor, 1]."""
        self.u_floor.fill_(float(floor))

    def decode(self, u: torch.Tensor) -> torch.Tensor:
        return self.rate_min * (self.rate_max / self.rate_min) ** u

    def encode(self, r: torch.Tensor) -> torch.Tensor:
        return (torch.minimum(torch.maximum(r, self.rate_min), self.rate_max) / self.rate_min).log() / (self.rate_max / self.rate_min).log()

    def add(self, rows: torch.Tensor, ended: np.ndarray, costs: np.ndarray | None = None) -> None:
        """`costs` is the same data as the row's cost columns; passing it avoids a GPU read."""
        self._cum_row.copy_(torch.as_tensor(self._cum_np, device=self.device))
        self.cum[self.pos * self.n_envs + self.env_index] = self._cum_row
        if costs is None:
            costs = rows[:, self.i_cost:self.i_cost + self.n_cost].cpu().numpy()
        self._cum_np += costs.astype(np.float64)
        self._cum_np[ended] = 0.0
        super().add(rows, ended)

    def levels(self, row_start, env, t, length, rate, capacity):
        """Deficit at step t for new rates: (V, self.n_cost). Rows past an episode's end are never reached, because cummin looks backward."""
        rows = (row_start[:, None] + self.steps_L) % self.rows
        idx = rows * self.n_envs + env[:, None]
        S = self.cum[idx]  # (V, L, 3)
        F = S - rate[:, None, :] * self.steps_f[None, :, None]
        low = torch.cummin(F, dim=1).values
        i = t[:, None, None].expand(-1, 1, self.n_cost)
        return (F.gather(1, i) - low.gather(1, i)).squeeze(1)

    def window_levels(self, row_start, env, t, rate, cost_t):
        """Deficits at t and t + 1 for new rates, looking back at most W steps: (V, self.n_cost) each. Steps before the episode's start repeat step 0."""
        k = (t[:, None] - self.steps_back).clamp_min(0)  # (V, W + 1), newest first
        idx = ((row_start[:, None] + k) % self.rows) * self.n_envs + env[:, None]
        F = self.cum[idx] - rate[:, None, :] * k[:, :, None].to(torch.float64)
        F_next = F[:, 0] + cost_t - rate
        return F[:, 0] - F.amin(dim=1), F_next - torch.minimum(F[:, :-1].amin(dim=1), F_next)

    def sample(self):
        d, B, V, E, i = self.device, self.batch_size, self.nb_virtual, self.n_envs, self.i_rew
        pick = self.valid[(torch.rand(B, device=d) * self.n_valid).long()]
        b = self.store[pick]
        pv = pick[:V]
        env = pv % E
        row = torch.div(pv, E, rounding_mode="floor")
        start, length = self.ep_start[pv], self.ep_len[pv]
        cur = (row - start) % self.rows
        fut = cur + (torch.rand(V, device=d) * (length - cur).float()).long()
        fut_idx = ((fut + start) % self.rows) * E + env
        goal_v = self.store[fut_idx][:, self.i_next + self.a0:self.i_next + self.a1]
        if self.keep_cmd is not None:
            goal_v = torch.where(self.keep_cmd, b[:V, self.d0:self.d0 + 3], goal_v)

        old_u = b[:V, self.d0 + 3:self.d1].to(torch.float64)
        spent = (self.cum[fut_idx] + self.store[fut_idx][:, self.i_cost:self.i_cost + self.n_cost].to(torch.float64)) / (fut + 1).to(torch.float64)[:, None]
        achieved_u = self.encode(spent)
        prior_u = self.u_floor + (1.0 - self.u_floor) * torch.rand((V, self.n_cost), device=d, dtype=torch.float64)
        if self.p_corner:
            hi = torch.maximum(self.u_floor, torch.full_like(self.u_floor, 0.25))
            tight = self.u_floor + (hi - self.u_floor) * torch.rand(V, device=d, dtype=torch.float64)
            corner = torch.ones((V, self.n_cost), device=d, dtype=torch.float64)
            corner.scatter_(1, torch.randint(0, self.n_cost, (V, 1), device=d), tight[:, None])
            prior_u = torch.where((torch.rand(V, device=d) < self.p_corner)[:, None], corner, prior_u)
        choice = torch.rand((V, self.n_cost), device=d)
        u = torch.where(choice < self.p_keep, old_u, torch.where(choice < self.p_keep + self.p_achieved, achieved_u, prior_u))

        rate = self.decode(u)
        cap = torch.maximum(rate * self.span, self.cap_floor)
        cost_t = b[:V, self.i_cost:self.i_cost + self.n_cost].to(torch.float64)
        if self.episode_budget:
            deficit = self.cum[pv]
            next_deficit = deficit + cost_t
        elif self.window:
            deficit, next_deficit = self.window_levels(start, env, cur, rate, cost_t)
        else:
            deficit = self.levels(start, env, cur, length, rate, cap)
            next_deficit = (deficit + cost_t - rate).clamp_min(0.0)
        level = (1.0 - deficit / cap).clamp(-1.0, 1.0).float()
        next_level = (1.0 - next_deficit / cap).clamp(-1.0, 1.0).float()
        overdrawn = (next_deficit > cap).any(dim=1)
        if self.conditioned:  # no bucket: levels stay full and nothing is ever overdrawn; the cost is paid through lambda(u) below
            level, next_level = torch.ones_like(level), torch.ones_like(next_level)
            overdrawn = torch.zeros_like(overdrawn)
            next_deficit = torch.zeros_like(next_deficit)

        goal = torch.cat((goal_v, u.float()), dim=1)
        b[:V, self.d0:self.d1] = goal
        b[:V, self.i_next + self.d0:self.i_next + self.d1] = goal
        b[:V, self.i_level:self.obs_dim] = level
        b[:V, self.i_next + self.i_level:self.i_next + self.obs_dim] = next_level
        base = relabel_reward(self.cfg, b[:V, self.i_next + self.a0:self.i_next + self.a1], goal_v, b[:V, i + 2], b[:V, i + 3], b[:V, i + 4], b[:V, i + 5], b[:V, i + 6])
        if getattr(self, "cat", None):  # CaT: no gate; the overdraft acts through the termination probability below
            alive = base + self.alive_bonus
        elif self.soft_overdraft:
            factor = torch.exp(-((next_deficit - cap).clamp_min(0.0) / cap).sum(dim=1)).float()
            if self.straight_ungated:
                s = b[:V, self.i_straight]
                alive = torch.minimum(base - s, (base - s) * factor) + s + self.alive_bonus
            else:
                alive = torch.minimum(base, base * factor) + self.alive_bonus
        elif self.straight_ungated:
            alive = torch.where(overdrawn, b[:V, self.i_straight], base) + self.alive_bonus
        else:
            alive = torch.where(overdrawn, torch.zeros_like(base), base) + self.alive_bonus
        b[:V, i] = torch.where(b[:V, i + 6] > 0.5, base, alive)
        if self.conditioned:  # every row pays lambda(u) x cost / r(u) at its own (stored or relabeled) budget
            u_all = b[:, self.d0 + 3:self.d1]
            rate_all = self.decode(u_all.to(torch.float64)).float()
            b[:, i] = b[:, i] - (self.lam_at(u_all) * b[:, self.i_cost:self.i_cost + self.n_cost] / rate_all).sum(1)
        elif self.lagrange:
            b[:, i] = b[:, i] - (self.lam * self.lag_scale * b[:, self.i_cost:self.i_cost + self.n_cost]).sum(1)
            if self.lagrange.get("pid") and self.lagrange["pid"].get("sum_norm", True):  # 21 Nov 2026: PID Lagrangian, OmniSafe's (r - lambda c) / (1 + lambda)
                b[:, i] = b[:, i] / (1.0 + self.lam.sum())
        if getattr(self, "cat", None):  # CaT on every sample (relabeled or not), from its own window overdraft at its own budget
            env_a = pick % E
            row_a = torch.div(pick, E, rounding_mode="floor")
            start_a = self.ep_start[pick]
            cur_a = (row_a - start_a) % self.rows
            rate_a = self.decode(b[:, self.d0 + 3:self.d1].to(torch.float64))
            cap_a = torch.maximum(rate_a * self.span, self.cap_floor)
            cost_a = b[:, self.i_cost:self.i_cost + self.n_cost].to(torch.float64)
            if self.episode_budget:
                nd_a = self.cum[pick] + cost_a
            else:  # rows [:V] were relabeled above with these same budgets; only the rest need their window looked up
                nd_a = torch.cat((next_deficit, self.window_levels(start_a[V:], env_a[V:], cur_a[V:], rate_a[V:], cost_a[V:])[1]), dim=0)
            viol = (nd_a / cap_a - 1.0).clamp_min(0.0)
            self.cat_cmax.mul_(self.cat_tau).add_((1.0 - self.cat_tau) * viol.amax(dim=0))
            delta = (self.cat_pmax * (viol / self.cat_cmax.clamp_min(1e-12)).clamp(0.0, 1.0).float()).amax(dim=1)
            delta = torch.where(b[:, i + 6] > 0.5, torch.zeros_like(delta), delta)
            self.cat_last_delta.copy_(delta)
            b[:, i] = b[:, i] - delta * b[:, i].clamp_min(0.0)  # only the positive part is scaled, so a violation never lifts a negative reward
            b[:, i + 1] = 1.0 - (1.0 - b[:, i + 1]) * (1.0 - delta)
        return self._finish(b[:, :self.obs_dim], b[:, self.i_act:self.i_rew], b[:, i], b[:, self.i_next:self.i_act], b[:, i + 1], self.gamma_pow[1], b)
