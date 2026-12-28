"""Simulated corporate network: 30 devices (18 workstations, 8 servers, 4 routers) and links.

Everything here is SIMULATED. IPs are private (10.0.x.x) or RFC 5737 documentation ranges.
"""
import numpy as np
import networkx as nx

SERVER_SPECS = [
    # name, router, ip_suffix, critical, restricted
    ("SRV-WEB", "RT-1", 10, False, False),
    ("SRV-MAIL", "RT-1", 11, False, False),
    ("SRV-DNS", "RT-1", 12, False, False),
    ("SRV-APP", "RT-2", 10, False, False),
    ("SRV-FILE", "RT-3", 10, False, False),
    ("SRV-BACKUP", "RT-3", 11, False, True),
    ("SRV-DB", "RT-4", 10, True, True),
    ("SRV-AUTH", "RT-4", 11, True, True),
]
ADMIN_WORKSTATIONS = ("WS-01", "WS-02")      # only these may touch restricted servers
EXTERNAL_ATTACKER_IP = "203.0.113.45"         # documentation range, simulated attacker C2
BENIGN_EXTERNAL_IPS = [f"93.184.216.{i}" for i in range(10, 30)]


def build_devices():
    """Return a list of 30 device dicts (deterministic)."""
    devices, did = [], 1
    for n in range(1, 5):
        devices.append(dict(device_id=did, name=f"RT-{n}", ip=f"10.0.0.{n}", dtype="router",
                            critical=False, restricted=False, router=None, status="active"))
        did += 1
    for name, router, suffix, crit, restr in SERVER_SPECS:
        subnet = int(router[-1])
        devices.append(dict(device_id=did, name=name, ip=f"10.0.{subnet}.{suffix}", dtype="server",
                            critical=crit, restricted=restr, router=router, status="active"))
        did += 1
    for i in range(1, 19):
        router = ("RT-2", "RT-3", "RT-4")[(i - 1) // 6]
        subnet = int(router[-1])
        devices.append(dict(device_id=did, name=f"WS-{i:02d}", ip=f"10.0.{subnet}.{100 + i}",
                            dtype="workstation", critical=False, restricted=False,
                            router=router, status="active"))
        did += 1
    return devices


def link_cost(risk):
    """Traversal cost of a link. Riskier (more exposed) links are 'cheaper' for an attacker,
    and the cost is always >= 1 so hop-count heuristics stay admissible."""
    return round(1.0 + 2.0 * risk, 3)


def build_links(devices, seed=42):
    """Return list of (u, v, risk) tuples. Risk in [0,1] = how exposed/weakly-protected the link is."""
    rng = np.random.default_rng(seed)
    links = [("RT-1", "RT-2", .1), ("RT-1", "RT-3", .1), ("RT-1", "RT-4", .1),
             ("RT-2", "RT-3", .2), ("RT-3", "RT-4", .2), ("RT-2", "RT-4", .6)]
    for d in devices:
        if d["dtype"] == "router":
            continue
        lo, hi = (0.1, 0.3) if d["dtype"] == "server" else (0.05, 0.35)
        links.append((d["name"], d["router"], round(float(rng.uniform(lo, hi)), 2)))
    # risky lateral workstation-to-workstation links (shadow IT / flat network segments)
    links += [("WS-07", "WS-13", .7), ("WS-11", "WS-16", .5), ("WS-03", "WS-09", .6), ("WS-05", "WS-12", .4)]
    return links


def build_graph(devices, links):
    """networkx graph used ONLY for storage/plotting; search algorithms are hand-written."""
    g = nx.Graph()
    for d in devices:
        g.add_node(d["name"], ip=d["ip"], dtype=d["dtype"], critical=d["critical"], restricted=d["restricted"])
    for u, v, risk in links:
        g.add_edge(u, v, risk=risk, cost=link_cost(risk))
    return g
