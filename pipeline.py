"""Pipeline glue: flows -> ML detection -> rules -> graph search -> Bayesian risk -> MDP action ->
analyst allocation -> execute simulated action -> text report.  Every step is logged to SQLite."""
import uuid
from dataclasses import dataclass, field

import pandas as pd

import config
from algorithms.bayesian import compute_risk
from algorithms.csp import (AllocationProblem, DEFAULT_ANALYSTS, SEVERITY_WEIGHT, evaluate, greedy, solve_csp)
from algorithms.genetic_algorithm import genetic_algorithm
from algorithms.mdp import DefenseMDP, state_from_risk, value_iteration
from algorithms.search import compare_algorithms
from database.db import Database, ACTIVE_STATUSES
from investigation.graph import layout
from knowledge_base.engine import RuleEngine, priority_level
from ml.train import load_or_train, predict
from response.actions import ResponseEngine
from response.report import build_report
from simulation.network import ADMIN_WORKSTATIONS, build_devices, build_graph, build_links


class SentinelContext:
    """Holds everything long-lived: DB, devices, graph, trained models, solved MDP, engines."""

    def __init__(self, db_path=":memory:", models_dir=config.MODELS_DIR, train_n=6000, seed=config.SEED, bundle=None):
        self.devices = build_devices()
        self.by_name = {d["name"]: d for d in self.devices}
        self.by_ip = {d["ip"]: d for d in self.devices}
        self.graph = build_graph(self.devices, build_links(self.devices, seed))
        self.pos = layout(self.graph)
        self.db = Database(db_path)
        self.db.seed_devices(self.devices)
        self.bundle = bundle or load_or_train(models_dir, n=train_n, seed=seed)
        self.mdp = DefenseMDP()
        self.solution = value_iteration(self.mdp)
        self.rules = RuleEngine()
        self.responder = ResponseEngine(self.db)
        self.analysts = [dict(a) for a in DEFAULT_ANALYSTS]


@dataclass
class PipelineResult:
    run_id: str
    n_flows: int = 0
    n_flagged: int = 0
    incident_ids: list = field(default_factory=list)
    allocation: dict = field(default_factory=dict)
    steps: list = field(default_factory=list)


def build_facts(flows, dev, flagged_ips):
    ip = dev["ip"]
    mine = flows[flows.src_ip == ip]
    touching = flows[(flows.src_ip == ip) | (flows.dst_ip == ip)]
    peers = (set(touching.src_ip) | set(touching.dst_ip)) - {ip}
    probes = mine[(mine.packets <= 4) & (mine.bytes <= 300) & (mine.protocol == "TCP")]
    restricted_ips = {d["ip"] for d in config_devices(dev)}
    restricted = 0
    if dev["dtype"] == "workstation" and dev["name"] not in ADMIN_WORKSTATIONS:
        restricted = int(mine.dst_ip.isin(restricted_ips).sum())
    return dict(
        failed_logins_total=int(mine.failed_logins.sum()),
        max_conn_per_min=int(mine.connections_per_min.max()) if len(mine) else 0,
        scan_targets=int(probes.dst_ip.nunique()),
        external_bytes=int(mine[~mine.dst_ip.str.startswith("10.")].bytes.sum()),
        restricted_access=restricted,
        flagged_peers=len(peers & flagged_ips),
        ml_max_prob=float(mine.attack_prob.max()) if len(mine) else 0.0,
        flagged_flows=int((mine.attack_prob >= config.ATTACK_THRESHOLD).sum()),
    )


_RESTRICTED_CACHE = {}


def config_devices(dev):
    from simulation.network import build_devices
    if "d" not in _RESTRICTED_CACHE:
        _RESTRICTED_CACHE["d"] = [d for d in build_devices() if d["restricted"]]
    return _RESTRICTED_CACHE["d"]


def required_skill(facts):
    if facts.get("possible_exfiltration") or facts.get("multi_stage_attack"):
        return "forensics"
    if facts.get("suspected_bruteforce") or facts.get("alert_unauthorized_access"):
        return "identity"
    return "network"


def bayes_bump(risk):
    return 2 if risk >= 0.9 else 1 if risk >= 0.5 else 0


def allocate(ctx, incident_rows):
    """Greedy vs CSP vs GA on the same incident set. Returns dict with all three + the chosen (GA) assignment."""
    incs = [dict(id=i["id"], severity=i["severity"], skill=i["skill"]) for i in incident_rows]
    prob = AllocationProblem(incs, [dict(a) for a in ctx.analysts])
    g = greedy(prob)
    c, stats = solve_csp(prob)
    ga, hist = genetic_algorithm(prob, seed_solution=c, seed=config.SEED)
    out = {"problem": prob, "greedy": g, "csp": c, "ga": ga, "csp_stats": stats, "ga_history": hist,
           "metrics": {k: evaluate(prob, s) for k, s in (("greedy", g), ("csp", c), ("ga", ga))}}
    return out


def run_pipeline(ctx, flows, mode="manual", model=config.DEFAULT_MODEL, target="SRV-DB", store_flows=True,
                 run_id=None):
    db, rid = ctx.db, run_id or uuid.uuid4().hex[:8]
    res = PipelineResult(run_id=rid, n_flows=len(flows))
    flows = flows.copy().reset_index(drop=True)

    # 1. flows
    db.log_step(rid, "flows", dict(n_flows=len(flows)))
    # 2. ML detection (skipped if the live monitor already scored these flows)
    if "attack_prob" not in flows.columns:
        flows = pd.concat([flows, predict(ctx.bundle, model, flows)], axis=1)
        flows = flows.rename(columns={"predicted_label": "predicted_label"})
    flagged = flows[flows.attack_prob >= config.ATTACK_THRESHOLD]
    res.n_flagged = len(flagged)
    if store_flows:
        db.add_flows(flows, rid)
    db.log_step(rid, "ml_detection", dict(model=model, flagged=len(flagged), by_label=flagged.predicted_label.value_counts().to_dict()))

    flagged_ips = set(flagged.src_ip)
    candidates = []
    for ip in flagged_ips:
        dev = ctx.by_ip.get(ip)
        if dev is None or db.active_incident_for(dev["name"]):
            continue
        facts = build_facts(flows, dev, flagged_ips)
        # 3. rule engine
        inf = ctx.rules.infer(facts, dev["name"])
        db.log_step(rid, "rules", dict(device=dev["name"], fired=[f["rule"] for f in inf.fired], score=inf.priority_score),
                    event_type="rule", src_ip=ip)
        if inf.priority_score < 2:          # rules act as a false-positive filter: watchlist only
            continue
        # 4. graph search from suspicious device to a critical server
        search = compare_algorithms(ctx.graph, dev["name"], target, repeats=10)
        db.log_step(rid, "graph_search", dict(device=dev["name"], target=target, astar_cost=search["A*"].cost))
        # 5. Bayesian risk
        risk, steps = compute_risk(facts["ml_max_prob"], len(inf.fired), facts["failed_logins_total"],
                                   facts["external_bytes"] >= config.EXTERNAL_BYTES_ALERT)
        db.log_step(rid, "bayesian", dict(device=dev["name"], risk=risk))
        # 6. MDP action + safety rule (the final decision is made when the action is executed, step 8)
        state = state_from_risk(risk, contained=db.device_status(dev["name"]) == "isolated")
        action = ctx.solution["policy"][state]
        db.log_step(rid, "mdp", dict(device=dev["name"], state=state, action=action))
        score = inf.priority_score + bayes_bump(risk)
        iid = db.create_incident(
            run_id=rid, device_name=dev["name"], device_ip=ip, status="open", severity=priority_level(score),
            priority_score=score, ml_prob=facts["ml_max_prob"], bayes_risk=risk, mdp_state=state, mdp_action=action,
            skill=required_skill(inf.facts), rules_json=inf.fired,
            details_json=dict(model=model, bayes_steps=steps, facts={k: v for k, v in facts.items()},
                              flagged_flows=facts["flagged_flows"], failed_logins_total=facts["failed_logins_total"],
                              max_conn_per_min=facts["max_conn_per_min"], scan_targets=facts["scan_targets"],
                              external_bytes=facts["external_bytes"], target=target,
                              search={n: dict(path=r.path, cost=r.cost, hops=r.path_length, nodes_explored=r.nodes_explored,
                                              time_ms=r.time_ms) for n, r in search.items()},
                              q_values=dict(zip(ctx.mdp.actions, ctx.solution["Q"][ctx.mdp.states.index(state)].round(2).tolist()))))
        res.incident_ids.append(iid)
        candidates.append((iid, dev, state, action, risk, flagged[flagged.src_ip == ip]))

    # 7. analyst allocation over ALL open incidents (before actions change their status)
    open_rows = db.incidents(["open", "pending_approval"])
    if open_rows:
        alloc = allocate(ctx, open_rows)
        res.allocation = alloc
        for inc in open_rows:
            val = alloc["ga"].get(inc["id"])
            db.update_incident(inc["id"], analyst=ctx.analysts[val[0]]["name"] if val else None,
                               slot=val[1] if val else None)
        db.log_step(rid, "allocation", dict(n_incidents=len(open_rows), metrics=alloc["metrics"]))

    # 8. execute simulated actions
    for iid, dev, state, action, risk, fl in candidates:
        ext = sorted(set(fl.dst_ip[~fl.dst_ip.str.startswith("10.")]))
        r = ctx.responder.propose(iid, dev["name"], action, risk, f"MDP policy in state '{state}' (risk {risk:.3f}).",
                                  "MDP value iteration", mode=mode, external_ips=ext)
        status = {"executed": "mitigated" if r["final_action"] in ("restrict", "isolate") else "open",
                  "pending": "pending_approval"}[r["status"]]
        det = db.incident(iid)["details"]
        det["safety_note"] = r["note"]
        db.update_incident(iid, status=status, final_action=r["final_action"], details_json=det)
        db.log_step(rid, "execute", dict(incident=iid, final=r["final_action"], status=r["status"]))
        # 9. report is generated on demand from stored data (see response.report.build_report)
    db.log_step(rid, "report", dict(incidents=res.incident_ids))
    res.steps = [e["event_type"] for e in db.rows("SELECT event_type FROM network_events WHERE run_id=? AND event_type!='flow'", (rid,))]
    return res


def report_for(ctx, incident_id):
    return build_report(ctx.db, incident_id)
