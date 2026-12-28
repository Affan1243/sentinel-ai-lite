import numpy as np
from algorithms.bayesian import compute_risk
from algorithms.mdp import DefenseMDP, value_iteration, state_from_risk
from knowledge_base.engine import RuleEngine
from response.safety import apply_safety_rule


def test_value_iteration_converges():
    m = DefenseMDP()
    r = value_iteration(m)
    assert r["converged"] and r["iterations"] < 2000
    # Bellman optimality holds at the fixed point
    Q = m.R + m.gamma * np.einsum("asn,n->sa", m.P, r["V"])
    assert np.allclose(Q.max(axis=1), r["V"], atol=1e-6)
    assert r["policy"]["Compromised"] == "isolate" and r["policy"]["Normal"] == "monitor"


def test_bayes_more_evidence_more_risk():
    low, _ = compute_risk(0.1, 0, 0, False)
    mid, _ = compute_risk(0.9, 0, 0, False)
    high, steps = compute_risk(0.95, 4, 40, True)
    assert low < mid < high and len(steps) == 4 and high > 0.99


def test_single_uncertain_ml_prediction_never_isolates():
    risk, _ = compute_risk(0.99, 0, 0, False)         # confident ML alone, nothing else
    assert risk < 0.9
    action, note = apply_safety_rule("isolate", risk)
    assert action == "escalate" and "SAFETY" in note
    assert apply_safety_rule("isolate", risk, analyst_approved=True)[0] == "isolate"
    assert state_from_risk(0.95) == "Compromised"


def base_facts(**kw):
    f = dict(failed_logins_total=0, max_conn_per_min=3, scan_targets=0, external_bytes=0, restricted_access=0,
             flagged_peers=0, ml_max_prob=0.1, flagged_flows=0)
    f.update(kw)
    return f


def test_rule_engine_fires_expected_rules_and_chains():
    eng = RuleEngine()
    assert eng.infer(base_facts()).fired == []
    r = eng.infer(base_facts(failed_logins_total=30, max_conn_per_min=60, scan_targets=8))
    names = [x["rule"] for x in r.fired]
    assert "R1_bruteforce_pattern" in names and "R2_port_scan_pattern" in names
    assert "R6_multi_stage_attack" in names                        # derived-fact chaining
    assert names.index("R6_multi_stage_attack") > max(names.index("R1_bruteforce_pattern"), names.index("R2_port_scan_pattern"))
    only_bf = [x["rule"] for x in eng.infer(base_facts(failed_logins_total=30, max_conn_per_min=60)).fired]
    assert "R6_multi_stage_attack" not in only_bf                  # needs BOTH derived facts
    r2 = eng.infer(base_facts(restricted_access=2, failed_logins_total=5))
    assert [x["rule"] for x in r2.fired] == ["R4_unauthorized_restricted_access"]
    assert len(eng.history) == 4
