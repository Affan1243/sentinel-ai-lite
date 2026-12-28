"""Template-based incident report. Every line is read from the SQLite records of the incident;
nothing is generated freely, so the report can never invent events."""
import pandas as pd


def build_timeline(db, incident_id):
    inc = db.incident(incident_id)
    rows = []
    for e in db.rows("SELECT timestamp, dst_ip, label, predicted_label, attack_prob, bytes, failed_logins FROM network_events "
                     "WHERE event_type='flow' AND src_ip=? AND attack_prob>=0.5 ORDER BY timestamp", (inc["device_ip"],)):
        rows.append(dict(time=e["timestamp"], source="detection",
                         event=f"Flow to {e['dst_ip']} flagged as {e['predicted_label']} (p={e['attack_prob']:.2f})"))
    rows.append(dict(time=inc["created_at"], source="incident", event=f"Incident #{incident_id} opened ({inc['severity']})"))
    for a in db.actions(incident_id):
        rows.append(dict(time=a["timestamp"], source="response", event=f"{a['action']} on {a['asset']} [{a['status']}]"))
    return pd.DataFrame(rows).sort_values("time").reset_index(drop=True)


def build_report(db, incident_id):
    inc = db.incident(incident_id)
    if inc is None:
        return "Incident not found."
    d = inc["details"]
    L = [f"INCIDENT REPORT #{incident_id}  (SIMULATED DATA - training exercise)", "=" * 60,
         f"Device        : {inc['device_name']} ({inc['device_ip']})",
         f"Opened        : {inc['created_at']}",
         f"Severity      : {inc['severity']} (priority score {inc['priority_score']})",
         f"Status        : {inc['status']}", "",
         "1. DETECTION",
         f"   Max ML attack probability: {inc['ml_prob']:.3f} using model '{d.get('model', '?')}'",
         f"   Flagged flows: {d.get('flagged_flows', '?')}; failed logins: {d.get('failed_logins_total', '?')}; "
         f"peak connections/min: {d.get('max_conn_per_min', '?')}; probed hosts: {d.get('scan_targets', '?')}; "
         f"bytes to external hosts: {d.get('external_bytes', '?')}", "",
         "2. RULES FIRED"]
    L += [f"   - [{r['rule']}] {r['why']}" for r in inc["rules"]] or ["   (none)"]
    L += ["", "3. BAYESIAN RISK (prior -> posterior)"]
    for s in d.get("bayes_steps", []):
        L.append(f"   {s['evidence']:<17} observed={s['observed']!s:<8} bin={s['bin']:<17} "
                 f"LR={s['likelihood_ratio']:<7} {s['prior']} -> {s['posterior']}")
    L.append(f"   Final P(compromised) = {inc['bayes_risk']:.4f}")
    L += ["", "4. GRAPH INVESTIGATION"]
    for name, r in d.get("search", {}).items():
        L.append(f"   {name:<4} cost={r['cost']} hops={r['hops']} explored={r['nodes_explored']}  path: {' > '.join(r['path'])}")
    L += ["", "5. DEFENSE DECISION",
          f"   MDP state: {inc['mdp_state']}   policy action: {inc['mdp_action']}   final action: {inc['final_action']}",
          f"   {d.get('safety_note', '')}", "",
          "6. ANALYST ALLOCATION",
          f"   Assigned analyst: {inc['analyst'] or 'unassigned (queued)'}  slot: {inc['slot'] if inc['slot'] is not None else '-'}",
          "", "7. ACTIONS (from response_actions table)"]
    L += [f"   #{a['id']} {a['timestamp']} {a['action']} on {a['asset']} - {a['status']} - algorithm={a['algorithm']}"
          for a in db.actions(incident_id)] or ["   (none)"]
    L += ["", "Note: all figures come from simulated traffic and assumed probabilities; no real systems were touched."]
    return "\n".join(L)
