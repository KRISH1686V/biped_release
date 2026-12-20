"""lagrange.warmup_steps, added 14 Nov 2026: fast/train.py makes no dual update before that many env steps. Checks the configs and the guard's text."""
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def test_tuning_configs_differ_from_c17lagmid_only_in_the_dual_settings():
    base = yaml.safe_load((REPO / "config/v2_deploy_budget_alpha30_c17lagmid_fit.yaml").read_text())
    for name in ("c17L2a", "c17L2b", "c17L2c", "c17L2d"):
        c = yaml.safe_load((REPO / f"config/v2_deploy_budget_alpha30_{name}_fit.yaml").read_text())
        lag, lag0 = c["token_budget"].pop("lagrange"), dict(base["token_budget"]["lagrange"])
        b = {k: v for k, v in base.items()}
        bt = dict(b["token_budget"]); bt.pop("lagrange"); 
        assert c["token_budget"] == bt
        assert {k: v for k, v in c.items() if k != "token_budget"} == {k: v for k, v in b.items() if k != "token_budget"}
        assert lag["limit"] == lag0["limit"] and lag["normalize"] is True and lag["max"] <= 10.0 and lag["lr"] <= 0.01 and "warmup_steps" in lag


def test_train_guards_the_dual_step_with_the_warmup():
    src = (REPO / "fast/train.py").read_text()
    assert 'dual_warmup = int(lagrange.get("warmup_steps", 0)) if lagrange else 0' in src
    assert "if steps >= dual_warmup:\n                    lam_now = replay.dual_step(dual_cost / dual_n)" in src
