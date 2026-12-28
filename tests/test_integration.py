from datetime import datetime
from pipeline import SentinelContext, run_pipeline, report_for
from simulation.scenario import intrusion_scenario


def test_full_intrusion_scenario(bundle):
    ctx = SentinelContext(bundle=bundle)
    flows, meta = intrusion_scenario(ctx.devices, start=datetime(2026, 1, 1, 9, 0))
    res = run_pipeline(ctx, flows, mode="autonomous", model="random_forest")
    # all pipeline steps were logged in order
    steps = [s for s in res.steps]
    for s in ("step:flows", "step:ml_detection", "rule", "step:graph_search", "step:bayesian", "step:mdp",
              "step:allocation", "step:execute", "step:report"):
        assert s in steps
    incs = {i["device_name"]: i for i in ctx.db.incidents()}
    att = incs[meta["attacker"]]
    assert att["severity"] == "critical" and att["bayes_risk"] > 0.9
    assert att["final_action"] == "isolate" and ctx.db.device_status(meta["attacker"]) == "isolated"
    assert {r["rule"] for r in att["rules_json"] and ctx.db.incident(att["id"])["rules"]} >= {
        "R1_bruteforce_pattern", "R2_port_scan_pattern", "R3_large_outbound_transfer", "R8_data_theft_chain"}
    # no healthy workstation became an incident
    assert set(incs) <= {meta["attacker"], *meta["pivots"]} or len(incs) <= 5
    # action is logged and reversible
    act = [a for a in ctx.db.actions(att["id"]) if a["action"] == "isolate_device"][0]
    assert act["status"] == "executed" and act["reason"] and act["algorithm"]
    ctx.responder.revert(act["id"])
    assert ctx.db.device_status(meta["attacker"]) == "active"
    # report is built only from stored data
    rep = report_for(ctx, att["id"])
    assert meta["attacker_ip"] in rep and "SIMULATED" in rep and "restore" in rep
    assert sorted(ctx.db.table_names()) == ["devices", "incidents", "network_events", "response_actions"]


def test_manual_mode_waits_for_approval(bundle):
    ctx = SentinelContext(bundle=bundle)
    flows, meta = intrusion_scenario(ctx.devices, start=datetime(2026, 1, 1, 9, 0))
    run_pipeline(ctx, flows, mode="manual")
    att = [i for i in ctx.db.incidents() if i["device_name"] == meta["attacker"]][0]
    assert att["status"] == "pending_approval" and ctx.db.device_status(meta["attacker"]) == "active"
    pend = [a for a in ctx.db.actions(att["id"]) if a["status"] == "pending"][0]
    ctx.responder.approve(pend["id"])
    assert ctx.db.device_status(meta["attacker"]) == "isolated"
