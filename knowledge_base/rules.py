"""Rule base for the forward-chaining engine. Each rule = IF conditions THEN conclusions + priority points.

Some rules use facts DERIVED by other rules (R6, R8) - that is what makes it *chaining*.
"""
from dataclasses import dataclass
from typing import Callable
from config import EXTERNAL_BYTES_ALERT


@dataclass
class Rule:
    name: str
    description: str
    condition: Callable[[dict], bool]
    conclusions: dict
    priority: int
    explain: Callable[[dict], str]


RULES = [
    Rule("R1_bruteforce_pattern", "Repeated failed logins together with unusual connection rate => suspected brute force",
         lambda f: f["failed_logins_total"] >= 10 and f["max_conn_per_min"] >= 30,
         {"suspected_bruteforce": True}, 2,
         lambda f: f"{f['failed_logins_total']} failed logins (>=10) and peak {f['max_conn_per_min']} connections/min (>=30)"),
    Rule("R2_port_scan_pattern", "One device sending tiny probe flows to many hosts => suspected port scan",
         lambda f: f["scan_targets"] >= 5,
         {"suspected_scan": True}, 1,
         lambda f: f"probed {f['scan_targets']} distinct hosts with tiny flows (>=5)"),
    Rule("R3_large_outbound_transfer", "Large data volume sent to an external address => possible exfiltration",
         lambda f: f["external_bytes"] >= EXTERNAL_BYTES_ALERT,
         {"possible_exfiltration": True}, 3,
         lambda f: f"{f['external_bytes'] / 1e6:.0f} MB sent to external hosts (>= {EXTERNAL_BYTES_ALERT / 1e6:.0f} MB)"),
    Rule("R4_unauthorized_restricted_access", "Non-admin device touching a restricted server with failed logins => alert",
         lambda f: f["restricted_access"] >= 1 and f["failed_logins_total"] >= 3,
         {"alert_unauthorized_access": True}, 2,
         lambda f: f"{f['restricted_access']} flows to restricted servers from a non-authorised device, {f['failed_logins_total']} failed logins"),
    Rule("R5_flagged_neighbours", "Device talks to several already-flagged devices => investigate neighbours",
         lambda f: f["flagged_peers"] >= 2,
         {"investigate_neighbours": True}, 1,
         lambda f: f"exchanged traffic with {f['flagged_peers']} other flagged devices (>=2)"),
    Rule("R6_multi_stage_attack", "Brute force AND scanning (both derived facts) => multi-stage attack",
         lambda f: f.get("suspected_bruteforce", False) and f.get("suspected_scan", False),
         {"multi_stage_attack": True}, 2,
         lambda f: "derived facts suspected_bruteforce and suspected_scan are both true"),
    Rule("R7_high_ml_confidence", "ML model is very confident (>=0.9) the device sent attack traffic => raise priority",
         lambda f: f["ml_max_prob"] >= 0.9,
         {"ml_high_confidence": True}, 1,
         lambda f: f"max ML attack probability {f['ml_max_prob']:.2f} (>=0.90)"),
    Rule("R8_data_theft_chain", "Recon/credential attack followed by large outbound transfer => data-theft kill chain",
         lambda f: f.get("possible_exfiltration", False) and (f.get("suspected_bruteforce", False)
                   or f.get("suspected_scan", False) or f.get("alert_unauthorized_access", False)),
         {"data_theft_kill_chain": True}, 3,
         lambda f: "possible_exfiltration is true AND an earlier attack-stage fact is true"),
]
