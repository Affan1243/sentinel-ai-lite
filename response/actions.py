"""SIMULATED defensive actions. Nothing touches a real network: an action only changes a status flag in
SQLite. Every action is logged (timestamp, asset, reason, algorithm) and is reversible.

Modes: 'manual'     - disruptive actions (restrict/isolate) wait as 'pending' until an analyst approves.
       'autonomous' - disruptive actions run immediately (still subject to the safety rule).
"""
from database.db import now
from response.safety import apply_safety_rule
from config import BAYES_ISOLATE_THRESHOLD

MDP_TO_ACTION = {"monitor": "monitor", "investigate": "investigate", "restrict": "restrict_connection",
                 "isolate": "isolate_device", "escalate": "escalate_to_analyst"}
DISRUPTIVE = {"restrict_connection", "isolate_device", "block_ip"}
STATUS_FOR = {"restrict_connection": "restricted", "isolate_device": "isolated"}


class ResponseEngine:
    def __init__(self, db, threshold=BAYES_ISOLATE_THRESHOLD):
        self.db, self.threshold = db, threshold

    # ---- core
    def _apply(self, action, asset):
        if action in STATUS_FOR:
            self.db.set_device_status(asset, STATUS_FOR[action])

    def propose(self, incident_id, device, mdp_action, risk, reason, algorithm, mode="manual",
                external_ips=(), analyst_approved=False):
        """Run the safety rule, then log/execute/pend the action(s). Returns dict(final_action, note, action_ids, status)."""
        final, note = apply_safety_rule(mdp_action, risk, analyst_approved, self.threshold)
        ids, status = [], "executed"
        act = MDP_TO_ACTION[final]
        full_reason = f"{reason} {note}".strip()
        if act in DISRUPTIVE and mode != "autonomous":
            status = "pending"
        ids.append(self.db.add_action(incident_id=incident_id, asset=device, asset_type="device", action=act,
                                      reason=full_reason, algorithm=algorithm, mode=mode, status=status))
        if status == "executed":
            self._apply(act, device)
        if final == "restrict":
            for ip in external_ips:                     # also block the external destination (simulated)
                ids.append(self.db.add_action(incident_id=incident_id, asset=ip, asset_type="ip", action="block_ip",
                                              reason=f"External destination of suspicious traffic. {reason}",
                                              algorithm=algorithm, mode=mode, status=status))
        if final != mdp_action:                         # safety downgrade: keep the proposed isolation for a human
            ids.append(self.db.add_action(incident_id=incident_id, asset=device, asset_type="device",
                                          action="isolate_device", algorithm=algorithm, mode=mode, status="pending",
                                          reason=f"Proposed by MDP policy; needs analyst approval. {note}"))
            status = "pending"
        return dict(final_action=final, note=note, action_ids=ids, status=status)

    # ---- human decisions
    def approve(self, action_id, analyst="analyst"):
        a = self.db.action(action_id)
        if not a or a["status"] != "pending":
            raise ValueError("action is not pending")
        if a["asset_type"] == "device":
            self._apply(a["action"], a["asset"])
        self.db.update_action(action_id, status="executed", approved_by=analyst)
        if a["incident_id"] and a["action"] in DISRUPTIVE:
            self.db.update_incident(a["incident_id"], status="mitigated", final_action=a["action"])

    def reject(self, action_id, analyst="analyst"):
        a = self.db.action(action_id)
        if not a or a["status"] != "pending":
            raise ValueError("action is not pending")
        self.db.update_action(action_id, status="rejected", approved_by=analyst)
        if a["incident_id"] and not any(x["status"] == "pending" for x in self.db.actions(a["incident_id"])):
            self.db.update_incident(a["incident_id"], status="open")

    def revert(self, action_id, analyst="analyst"):
        """Undo an executed disruptive action (restore device / unblock IP) and log the restore."""
        a = self.db.action(action_id)
        if not a or a["status"] != "executed" or a["action"] not in DISRUPTIVE:
            raise ValueError("only executed restrict/isolate/block actions can be reverted")
        if a["asset_type"] == "device":
            self.db.set_device_status(a["asset"], "active")
        self.db.update_action(action_id, status="reverted", reverted_at=now())
        self.db.add_action(incident_id=a["incident_id"], asset=a["asset"], asset_type=a["asset_type"],
                           action="restore", reason=f"Reverted action #{action_id} ({a['action']})",
                           algorithm="analyst", mode="manual", status="executed", approved_by=analyst, reversible=0)
        if a["incident_id"]:
            self.db.update_incident(a["incident_id"], status="open")

    def manual_action(self, incident_id, device, mdp_action, analyst="analyst"):
        """Analyst-initiated action: analyst approval satisfies the safety rule."""
        r = self.propose(incident_id, device, mdp_action, risk=1.0, reason=f"Manual action by {analyst}.",
                         algorithm="analyst", mode="autonomous", analyst_approved=True)
        if MDP_TO_ACTION[mdp_action] in DISRUPTIVE:
            self.db.update_incident(incident_id, status="mitigated", final_action=MDP_TO_ACTION[mdp_action])
        return r
