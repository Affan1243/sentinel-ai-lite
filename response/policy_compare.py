"""Compare the MDP policy with a fixed rule over simulated incident runs.

Each run is one ALERT whose hidden truth is malicious (40%) or benign (60%).
  ML score : malicious ~ Beta(5,2.5) (mean .67), benign ~ Beta(3,4) (mean .43)  - so ML alone is noisy.
  Other evidence (failed logins, rules fired, outbound) is richer for malicious devices.
FIXED RULE : "isolate if ML says attack (score>=0.5)", decided once.
MDP AGENT  : Bayesian risk -> MDP state -> policy action -> safety rule; it can investigate (collect more
             evidence), restrict, escalate to an analyst (90% accurate) or isolate. Horizon = 8 steps.
Costs (same for both): damage 20/step while a real threat is uncontained (x0.4 if restricted),
isolate 10 (+30 if the device was benign = false isolation), restrict 4/step, investigate 1, escalate 3.
"""
import numpy as np
import pandas as pd
from algorithms.bayesian import compute_risk
from algorithms.mdp import state_from_risk
from response.safety import apply_safety_rule

DAMAGE_STEP, HORIZON = 20, 8


def _fixed(mal, ml):
    if ml >= 0.5:
        return dict(contained=mal, false_isolation=not mal, cost=10 + (0 if mal else 30))
    return dict(contained=False, false_isolation=False, cost=DAMAGE_STEP * HORIZON if mal else 0)


def _mdp(mal, ml, fl, ru, out, policy, rng, threshold):
    contained = false_iso = restricted = False
    cost = 0.0
    for _ in range(HORIZON):
        risk, _ = compute_risk(ml, ru, fl, out)
        action, _ = apply_safety_rule(policy[state_from_risk(risk)], risk, False, threshold)
        rounds = 1
        if action == "isolate":
            cost += 10 + (0 if mal else 30)
            contained, false_iso = mal, not mal
            break
        if action == "restrict":
            cost += 4
            restricted = True
        elif action == "investigate":
            cost += 1
            rounds = 2
        elif action == "escalate":
            cost += 3
            if rng.random() < 0.9:                      # analyst judges correctly
                if mal:
                    cost += 10
                    contained = True
                break                                   # benign: analyst releases it, no further cost
            if not mal:                                 # analyst wrong on a benign device -> false isolation
                cost += 40
                false_iso = True
                break
        if mal:
            cost += DAMAGE_STEP * (0.4 if restricted else 1)
        elif restricted:
            cost += 4                                   # business disruption on a healthy device
        for _ in range(rounds):                         # new evidence arrives
            fl += rng.poisson(5 if mal else 0.5)
            ru += rng.poisson(0.8 if mal else 0.15)
    return dict(contained=contained, false_isolation=false_iso, cost=cost)


def simulate_policies(solution, n_runs=50, seed=42, p_malicious=0.4, threshold=0.9):
    """Returns (per_run DataFrame, summary DataFrame)."""
    rng = np.random.default_rng(seed)
    policy, rows = solution["policy"], []
    for run in range(n_runs):
        mal = bool(rng.random() < p_malicious)
        ml = rng.beta(5, 2.5) if mal else rng.beta(3, 4)
        fl, ru = int(rng.poisson(14 if mal else 1.5)), int(rng.poisson(2.5 if mal else 0.4))
        out = bool(rng.random() < (0.4 if mal else 0.03))
        sub = np.random.default_rng(seed * 1000 + run)
        for name, res in (("fixed_rule", _fixed(mal, ml)), ("mdp_policy", _mdp(mal, ml, fl, ru, out, policy, sub, threshold))):
            rows.append(dict(run=run, policy=name, malicious=mal, ml_score=round(float(ml), 3), **res))
    per = pd.DataFrame(rows)
    summ = per.groupby("policy").apply(lambda g: pd.Series(dict(
        malicious_incidents=int(g.malicious.sum()),
        contained_incidents=int((g.contained & g.malicious).sum()),
        false_isolations=int(g.false_isolation.sum()),
        missed_incidents=int((g.malicious & ~g.contained).sum()),
        total_cost=float(g.cost.sum()), mean_cost=float(g.cost.mean()))), include_groups=False).reset_index()
    return per, summ
