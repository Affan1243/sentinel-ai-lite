"""SQLite storage: exactly 4 tables - devices, network_events, incidents, response_actions.

`network_events` is a generic event log: event_type 'flow' rows hold traffic; 'step:*' rows are
the pipeline log (one per pipeline step) and 'rule' rows are the investigation history.
"""
import json
import sqlite3
import threading
from datetime import datetime

SCHEMA = """
CREATE TABLE IF NOT EXISTS devices(id INTEGER PRIMARY KEY, name TEXT UNIQUE, ip TEXT, dtype TEXT,
    critical INTEGER, restricted INTEGER, status TEXT);
CREATE TABLE IF NOT EXISTS network_events(id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, timestamp TEXT,
    event_type TEXT, src_ip TEXT, dst_ip TEXT, dst_port INTEGER, protocol TEXT, duration REAL, packets INTEGER,
    bytes INTEGER, failed_logins INTEGER, connections_per_min INTEGER, label TEXT, predicted_label TEXT,
    attack_prob REAL, details TEXT);
CREATE TABLE IF NOT EXISTS incidents(id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, device_name TEXT,
    device_ip TEXT, created_at TEXT, status TEXT, severity TEXT, priority_score INTEGER, ml_prob REAL,
    bayes_risk REAL, mdp_state TEXT, mdp_action TEXT, final_action TEXT, analyst TEXT, slot INTEGER, skill TEXT,
    rules_json TEXT, details_json TEXT);
CREATE TABLE IF NOT EXISTS response_actions(id INTEGER PRIMARY KEY AUTOINCREMENT, incident_id INTEGER,
    timestamp TEXT, asset TEXT, asset_type TEXT, action TEXT, reason TEXT, algorithm TEXT, mode TEXT,
    status TEXT, approved_by TEXT, reversible INTEGER, reverted_at TEXT);
"""
ACTIVE_STATUSES = ("open", "pending_approval", "mitigated")


def now():
    return datetime.now().isoformat(timespec="seconds")


class Database:
    def __init__(self, path=":memory:"):
        self.path = str(path)
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self.lock:
            self.conn.executescript(SCHEMA)
            self.conn.commit()

    # ---- generic helpers
    def run(self, sql, params=()):
        with self.lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur.lastrowid

    def rows(self, sql, params=()):
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def df(self, sql, params=()):
        import pandas as pd
        return pd.DataFrame(self.rows(sql, params))

    # ---- devices
    def seed_devices(self, devices):
        with self.lock:
            for d in devices:
                self.conn.execute("INSERT OR IGNORE INTO devices VALUES(?,?,?,?,?,?,?)",
                                  (d["device_id"], d["name"], d["ip"], d["dtype"], int(d["critical"]),
                                   int(d["restricted"]), "active"))
            self.conn.commit()

    def devices(self):
        return self.rows("SELECT * FROM devices ORDER BY id")

    def set_device_status(self, name, status):
        self.run("UPDATE devices SET status=? WHERE name=?", (status, name))

    def device_status(self, name):
        r = self.rows("SELECT status FROM devices WHERE name=?", (name,))
        return r[0]["status"] if r else None

    def blocked_ips(self):
        """IPs whose traffic is dropped: isolated devices + explicit block_ip actions that are still active."""
        a = self.rows("SELECT d.ip FROM devices d WHERE d.status='isolated'")
        b = self.rows("SELECT asset FROM response_actions WHERE action='block_ip' AND status='executed'")
        return {r["ip"] for r in a} | {r["asset"] for r in b}

    # ---- events
    def add_flows(self, df, run_id):
        cols = ["timestamp", "src_ip", "dst_ip", "dst_port", "protocol", "duration", "packets", "bytes",
                "failed_logins", "connections_per_min", "label"]
        rows = []
        for r in df.to_dict("records"):
            rows.append((run_id, r["timestamp"], "flow", *[r[c] for c in cols[1:]], r.get("predicted_label"),
                         r.get("attack_prob"), None))
        with self.lock:
            self.conn.executemany("INSERT INTO network_events(run_id,timestamp,event_type,src_ip,dst_ip,dst_port,"
                                  "protocol,duration,packets,bytes,failed_logins,connections_per_min,label,"
                                  "predicted_label,attack_prob,details) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
            self.conn.commit()

    def log_step(self, run_id, step, details, event_type=None, src_ip=None):
        self.run("INSERT INTO network_events(run_id,timestamp,event_type,src_ip,details) VALUES(?,?,?,?,?)",
                 (run_id, now(), event_type or f"step:{step}", src_ip, json.dumps(details, default=str)))

    # ---- incidents
    def create_incident(self, **f):
        f.setdefault("created_at", now())
        for k in ("rules_json", "details_json"):
            if k in f and not isinstance(f[k], str):
                f[k] = json.dumps(f[k], default=str)
        cols = ",".join(f)
        return self.run(f"INSERT INTO incidents({cols}) VALUES({','.join('?' * len(f))})", tuple(f.values()))

    def update_incident(self, iid, **f):
        for k in ("rules_json", "details_json"):
            if k in f and not isinstance(f[k], str):
                f[k] = json.dumps(f[k], default=str)
        self.run(f"UPDATE incidents SET {','.join(k + '=?' for k in f)} WHERE id=?", (*f.values(), iid))

    def incident(self, iid):
        r = self.rows("SELECT * FROM incidents WHERE id=?", (iid,))
        if not r:
            return None
        r = r[0]
        r["rules"] = json.loads(r["rules_json"] or "[]")
        r["details"] = json.loads(r["details_json"] or "{}")
        return r

    def incidents(self, statuses=None):
        if statuses:
            q = ",".join("?" * len(statuses))
            return self.rows(f"SELECT * FROM incidents WHERE status IN ({q}) ORDER BY id", tuple(statuses))
        return self.rows("SELECT * FROM incidents ORDER BY id")

    def active_incident_for(self, device_name):
        r = self.rows("SELECT id FROM incidents WHERE device_name=? AND status IN ('open','pending_approval','mitigated')",
                      (device_name,))
        return r[0]["id"] if r else None

    # ---- actions
    def add_action(self, **f):
        f.setdefault("timestamp", now())
        f.setdefault("reversible", 1)
        cols = ",".join(f)
        return self.run(f"INSERT INTO response_actions({cols}) VALUES({','.join('?' * len(f))})", tuple(f.values()))

    def action(self, aid):
        r = self.rows("SELECT * FROM response_actions WHERE id=?", (aid,))
        return r[0] if r else None

    def update_action(self, aid, **f):
        self.run(f"UPDATE response_actions SET {','.join(k + '=?' for k in f)} WHERE id=?", (*f.values(), aid))

    def actions(self, incident_id=None):
        if incident_id is None:
            return self.rows("SELECT * FROM response_actions ORDER BY id DESC")
        return self.rows("SELECT * FROM response_actions WHERE incident_id=? ORDER BY id", (incident_id,))

    # ---- maintenance
    def reset_runtime(self):
        """Clear events/incidents/actions and restore all devices to 'active' (devices table is kept)."""
        with self.lock:
            for t in ("network_events", "incidents", "response_actions"):
                self.conn.execute(f"DELETE FROM {t}")
            self.conn.execute("UPDATE devices SET status='active'")
            self.conn.commit()

    def table_names(self):
        return [r["name"] for r in self.rows("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
