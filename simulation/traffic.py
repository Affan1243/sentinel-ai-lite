"""Seeded traffic generator producing network flows (normal + 3 attack types).

Flow columns: timestamp, src_ip, dst_ip, dst_port, protocol, duration, packets, bytes,
failed_logins, connections_per_min, label.  Normal traffic is deliberately a bit noisy
(software updates, typo'd passwords, big internal backups) so the ML task is not trivial.
"""
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from simulation.network import ADMIN_WORKSTATIONS, EXTERNAL_ATTACKER_IP, BENIGN_EXTERNAL_IPS

FLOW_COLUMNS = ["timestamp", "src_ip", "dst_ip", "dst_port", "protocol", "duration", "packets",
                "bytes", "failed_logins", "connections_per_min", "label"]
ATTACK_KINDS = ["brute_force", "port_scan", "exfiltration"]


class TrafficGenerator:
    def __init__(self, devices, seed=42, start=None):
        self.rng = np.random.default_rng(seed)
        self.devices = devices
        self.by_name = {d["name"]: d for d in devices}
        self.ws = [d for d in devices if d["dtype"] == "workstation"]
        self.clock = start or datetime.now()
        self.episodes = []          # live attack episodes: dict(kind, src, remaining)

    # ------------------------------------------------------------------ helpers
    def _ts(self, ts):
        return ts.isoformat(timespec="seconds")

    def _row(self, ts, src_ip, dst_ip, port, proto, dur, pkts, nbytes, fails, cpm, label):
        return dict(timestamp=self._ts(ts), src_ip=src_ip, dst_ip=dst_ip, dst_port=int(port), protocol=proto,
                    duration=round(float(dur), 3), packets=int(pkts), bytes=int(nbytes),
                    failed_logins=int(fails), connections_per_min=int(cpm), label=label)

    def _pkts(self, nbytes):
        return max(1, int(nbytes / self.rng.uniform(200, 1200)))

    def _choice(self, seq):
        return seq[int(self.rng.integers(len(seq)))]

    # ------------------------------------------------------------------ normal traffic
    def normal_flow(self, ts):
        r = self.rng
        if r.random() < 0.22:   # server-to-server traffic
            src, dst, port, big = self._choice([("SRV-APP", "SRV-DB", 3306, False), ("SRV-FILE", "SRV-BACKUP", 873, True),
                                                ("SRV-WEB", "SRV-DNS", 53, False), ("SRV-MAIL", "SRV-DNS", 53, False)])
            nbytes = r.lognormal(18.5, 0.7) if big else (r.lognormal(5.2, 0.4) if port == 53 else r.lognormal(9, 1))
            proto = "UDP" if port == 53 else "TCP"
            return self._row(ts, self.by_name[src]["ip"], self.by_name[dst]["ip"], port, proto,
                             r.lognormal(3.5, .5) if big else r.lognormal(-1, .7), self._pkts(nbytes), nbytes,
                             0, 1 + r.poisson(3), "normal")
        src = self._choice(self.ws)
        p = r.random()
        fails, cpm = (r.poisson(0.08), 1 + r.poisson(3))
        if r.random() < 0.08:   # noisy-but-benign: software update storm, user mistyping password
            cpm, fails = int(r.integers(25, 60)), int(r.integers(0, 4))
        if p < 0.12:
            dst, port, proto = self._choice(BENIGN_EXTERNAL_IPS), 443, "TCP"
            nbytes, dur = r.lognormal(12.2, 1.3), r.lognormal(0.8, .8)
        elif src["name"] in ADMIN_WORKSTATIONS and p < 0.22:
            t = self._choice([("SRV-DB", 3306), ("SRV-AUTH", 389), ("SRV-BACKUP", 873)])
            dst, port, proto = self.by_name[t[0]]["ip"], t[1], "TCP"
            nbytes, dur = r.lognormal(9, 1), r.lognormal(0, .8)
        else:
            t = self._choice([("SRV-WEB", 443), ("SRV-WEB", 443), ("SRV-WEB", 443), ("SRV-MAIL", 993), ("SRV-MAIL", 993),
                              ("SRV-DNS", 53), ("SRV-DNS", 53), ("SRV-DNS", 53), ("SRV-APP", 8080), ("SRV-FILE", 445)])
            dst, port = self.by_name[t[0]]["ip"], t[1]
            proto = "UDP" if port == 53 else "TCP"
            nbytes = r.lognormal(5.2, .4) if port == 53 else r.lognormal(8.5, 1.3)
            dur = r.lognormal(-1, .7) if port == 53 else r.lognormal(0, .8)
        return self._row(ts, src["ip"], dst, port, proto, dur, self._pkts(nbytes), nbytes, fails, cpm, "normal")

    # ------------------------------------------------------------------ attack traffic
    def attack_flow(self, kind, src, ts, stealth=False, dst=None, nbytes=None):
        """One attack flow from device dict `src`. `stealth` makes it look closer to normal."""
        r = self.rng
        if kind == "brute_force":
            t = dst or self._choice(["SRV-AUTH", "SRV-DB", "SRV-FILE", "SRV-AUTH"])
            port = {"SRV-AUTH": self._choice([22, 3389, 389]), "SRV-DB": 22, "SRV-FILE": 445}.get(t, 22)
            fails, cpm = ((int(r.integers(2, 7)), int(r.integers(10, 35))) if stealth
                          else (int(r.integers(8, 40)), int(r.integers(30, 90))))
            b = int(r.integers(2000, 60000)) if stealth else int(r.integers(600, 6000))
            return self._row(ts, src["ip"], self.by_name[t]["ip"], port, "TCP", r.uniform(.3, 4),
                             int(r.integers(8, 40)), b, fails, cpm, kind)
        if kind == "port_scan":
            others = [d for d in self.devices if d["name"] != src["name"]]
            t = dst or self._choice(others)["name"]
            cpm = int(r.integers(15, 60)) if stealth else int(r.integers(80, 400))
            return self._row(ts, src["ip"], self.by_name[t]["ip"], int(self._choice([21, 22, 23, 80, 135, 139, 445, 1433, 3306, 3389, 8080])),
                             "TCP", r.uniform(.001, .2), int(r.integers(1, 7)) if stealth else int(r.integers(1, 4)),
                             int(r.integers(40, 900)) if stealth else int(r.integers(40, 200)), 0, cpm, kind)
        if kind == "exfiltration":
            b = nbytes if nbytes is not None else max(8e6 if stealth else 15e6, r.lognormal(17.8 if stealth else 18.2, 0.8))
            return self._row(ts, src["ip"], EXTERNAL_ATTACKER_IP, self._choice([443, 21, 8443]), "TCP",
                             r.uniform(30, 600), self._pkts(b), b, 0, int(r.integers(1, 5)), kind)
        raise ValueError(kind)

    # ------------------------------------------------------------------ datasets
    def dataset(self, n=6000, attack_frac=0.10, stealth_prob=0.35):
        """Labelled training dataset (shuffled). ~attack_frac of rows are attacks (class imbalance)."""
        rows, ts = [], self.clock
        n_att = int(n * attack_frac)
        kinds = self.rng.choice(ATTACK_KINDS, size=n_att, p=[.4, .4, .2])
        schedule = ["normal"] * (n - n_att) + list(kinds)
        for k in self.rng.permutation(schedule):
            ts += timedelta(seconds=1)
            if k == "normal":
                rows.append(self.normal_flow(ts))
            else:
                rows.append(self.attack_flow(k, self._choice(self.ws), ts, stealth=self.rng.random() < stealth_prob))
        return pd.DataFrame(rows, columns=FLOW_COLUMNS)

    # ------------------------------------------------------------------ live stream
    def start_episode(self, kind=None, src_name=None, length=None):
        kind = kind or self._choice(ATTACK_KINDS)
        src = self.by_name[src_name] if src_name else self._choice(self.ws)
        self.episodes.append(dict(kind=kind, src=src, remaining=length or int(self.rng.integers(5, 10))))

    def next_batch(self, n_normal=8, attack_prob=0.12, blocked_ips=frozenset()):
        """Flows for one live tick; attack episodes span several ticks. Blocked sources are dropped."""
        rows = []
        for _ in range(n_normal):
            self.clock += timedelta(seconds=float(self.rng.uniform(.2, 1.0)))
            rows.append(self.normal_flow(self.clock))
        if not self.episodes and self.rng.random() < attack_prob:
            self.start_episode()
        for ep in list(self.episodes):
            for _ in range(int(self.rng.integers(1, 4))):
                self.clock += timedelta(seconds=float(self.rng.uniform(.1, .6)))
                rows.append(self.attack_flow(ep["kind"], ep["src"], self.clock))
                ep["remaining"] -= 1
            if ep["remaining"] <= 0:
                self.episodes.remove(ep)
        df = pd.DataFrame(rows, columns=FLOW_COLUMNS)
        if blocked_ips:
            df = df[~df.src_ip.isin(blocked_ips)]
        return df.reset_index(drop=True)


def generate_dataset(devices, n=6000, seed=42, attack_frac=0.10):
    return TrafficGenerator(devices, seed=seed, start=datetime(2026, 1, 1, 9, 0)).dataset(n, attack_frac)
