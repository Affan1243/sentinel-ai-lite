"""Scripted scenario "Corporate Network Intrusion".

Story (all simulated):
  1. attacker workstation brute-forces logins on the authentication / database servers
  2. it scans internal hosts and probes two other workstations (pivots)
  3. the two pivots also misbehave (they were reached laterally)
  4. attacker sends a large transfer to an external IP
Normal background traffic is mixed in for the whole window.
"""
from datetime import datetime, timedelta
import pandas as pd
from simulation.traffic import TrafficGenerator, FLOW_COLUMNS


def intrusion_scenario(devices, seed=7, start=None, attacker="WS-07", pivots=("WS-11", "WS-12"),
                       background=240, duration_min=30):
    start = start or (datetime.now() - timedelta(minutes=duration_min))
    g = TrafficGenerator(devices, seed=seed, start=start)
    r, by = g.rng, g.by_name
    at = lambda lo, hi: start + timedelta(seconds=float(r.uniform(lo, hi)) * 60)  # minute offsets
    rows = [g.normal_flow(at(0, duration_min)) for _ in range(background)]

    for _ in range(12):                                   # phase 1: brute force
        rows.append(g.attack_flow("brute_force", by[attacker], at(2, 8), dst=["SRV-AUTH", "SRV-DB"][int(r.integers(2))]))
    targets = [d["name"] for d in devices if d["name"] not in (attacker,)]
    for t in r.permutation(targets)[:10]:                 # phase 2: scan 10 distinct hosts
        rows.append(g.attack_flow("port_scan", by[attacker], at(9, 14), dst=str(t)))
    for p in pivots:                                      # probes of pivots + pivots misbehave
        rows.append(g.attack_flow("port_scan", by[attacker], at(10, 15), dst=p))
        for _ in range(5):
            rows.append(g.attack_flow("brute_force", by[p], at(12, 18), dst="SRV-FILE"))
    for _ in range(3):                                    # phase 3: exfiltration
        rows.append(g.attack_flow("exfiltration", by[attacker], at(22, 27), nbytes=float(r.uniform(120e6, 400e6))))

    df = pd.DataFrame(rows, columns=FLOW_COLUMNS).sort_values("timestamp").reset_index(drop=True)
    meta = dict(attacker=attacker, attacker_ip=by[attacker]["ip"], pivots=list(pivots),
                attack_flows=int((df.label != "normal").sum()), total_flows=len(df))
    return df, meta
