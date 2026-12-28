"""Analyst allocation as a Constraint Satisfaction Problem (CSP) + greedy baseline.

Variables : incidents.   Values: (analyst, time-slot) pairs.
Constraints:
  1. skill match            - analyst must have the skill the incident needs
  2. one analyst at a time  - no two incidents share the same (analyst, slot)   [all-different]
  3. critical first         - deadline slots: critical<=0, high<=1, medium<=2, low<=3
Solver: backtracking + MRV (pick the incident with the fewest legal values) + forward checking
(after each assignment remove the used (analyst, slot) from other domains; empty domain => backtrack).
If no complete assignment exists (more incidents than capacity) the lowest-severity incident is
dropped to the "unassigned queue" and we retry (constraint relaxation).
"""
from dataclasses import dataclass, field

SEVERITY_WEIGHT = {"low": 1, "medium": 2, "high": 4, "critical": 8}
MAX_SLOT = {"critical": 0, "high": 1, "medium": 2, "low": 3}
SLOT_MINUTES, N_SLOTS = 30, 4
UNASSIGNED_DELAY = N_SLOTS * SLOT_MINUTES + 60      # minutes charged to an incident nobody handles
DEFAULT_ANALYSTS = [dict(name="Alice", skills={"network", "identity"}, response_min=5),
                    dict(name="Bob", skills={"forensics", "network"}, response_min=8),
                    dict(name="Chen", skills={"identity", "forensics"}, response_min=12)]


@dataclass
class AllocationProblem:
    incidents: list            # dicts: id, severity, skill
    analysts: list = field(default_factory=lambda: [dict(a) for a in DEFAULT_ANALYSTS])

    def domain(self, inc):
        """All legal (analyst_idx, slot) values for an incident."""
        return [(a, s) for a, an in enumerate(self.analysts) if inc["skill"] in an["skills"]
                for s in range(min(N_SLOTS, MAX_SLOT[inc["severity"]] + 1))]

    def delay(self, inc, val):
        if val is None:
            return UNASSIGNED_DELAY
        a, s = val
        return s * SLOT_MINUTES + self.analysts[a]["response_min"]


def evaluate(problem, solution):
    """solution: {incident_id: (analyst, slot) | None}. Same yardstick for greedy, CSP and GA."""
    used, conflicts, bad_skill, late, wdelay, unassigned = set(), 0, 0, 0, 0.0, 0
    for inc in problem.incidents:
        val = solution.get(inc["id"])
        wdelay += SEVERITY_WEIGHT[inc["severity"]] * problem.delay(inc, val)
        if val is None:
            unassigned += 1
            continue
        a, s = val
        conflicts += val in used
        used.add(val)
        bad_skill += inc["skill"] not in problem.analysts[a]["skills"]
        late += s > MAX_SLOT[inc["severity"]]
    return dict(weighted_delay=wdelay, unassigned=unassigned, conflicts=conflicts + bad_skill + late)


def greedy(problem):
    """Baseline: highest severity first; each takes the earliest slot with the first free matching analyst."""
    sol, used = {}, set()
    for inc in sorted(problem.incidents, key=lambda i: -SEVERITY_WEIGHT[i["severity"]]):
        opts = sorted((v for v in problem.domain(inc) if v not in used), key=lambda v: (v[1], v[0]))
        sol[inc["id"]] = opts[0] if opts else None
        if opts:
            used.add(opts[0])
    return sol


def solve_csp(problem, node_limit=200000):
    """Return (solution, stats). stats: nodes, backtracks, dropped (list of unassigned incident ids)."""
    stats = dict(nodes=0, backtracks=0, dropped=[])
    incs = {i["id"]: i for i in problem.incidents}
    # incidents nobody is skilled for can never be assigned -> dropped up front
    keep = [i["id"] for i in problem.incidents if problem.domain(i)]
    stats["dropped"] = [i["id"] for i in problem.incidents if not problem.domain(i)]

    def search(assign, domains):
        if len(assign) == len(keep):
            return assign
        stats["nodes"] += 1
        if stats["nodes"] > node_limit:
            return None
        # MRV: fewest remaining values, ties -> more severe incident first
        var = min((v for v in keep if v not in assign),
                  key=lambda v: (len(domains[v]), -SEVERITY_WEIGHT[incs[v]["severity"]], v))
        for val in sorted(domains[var], key=lambda x: problem.delay(incs[var], x)):
            new = {v: ([x for x in d if x != val] if v != var and v not in assign else d) for v, d in domains.items()}
            if any(not new[v] for v in keep if v not in assign and v != var):   # forward check
                stats["backtracks"] += 1
                continue
            res = search({**assign, var: val}, new)
            if res is not None:
                return res
            stats["backtracks"] += 1
        return None

    while True:
        doms = {v: problem.domain(incs[v]) for v in keep}
        sol = search({}, doms) if keep else {}
        if sol is not None:
            break
        drop = min(keep, key=lambda v: (SEVERITY_WEIGHT[incs[v]["severity"]], -v))   # least severe, newest
        keep.remove(drop)
        stats["dropped"].append(drop)
    full = {i["id"]: sol.get(i["id"]) for i in problem.incidents}
    return full, stats
