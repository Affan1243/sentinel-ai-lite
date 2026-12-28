"""Hand-written graph search: BFS, DFS, UCS, A*.  (networkx is only the graph container.)

Edge attribute `cost` = 1 + 2*risk.  BFS/DFS ignore cost while searching (we still report the
cost of the path they find).  UCS and A* are cost-optimal.
A* heuristic h(n) = (min link cost in the graph) * (hop distance from n to the goal).
It is admissible AND consistent because every edge costs >= min cost and changes hop distance by <= 1,
so A* returns the same optimal cost as UCS but usually expands fewer nodes.
"""
import heapq
import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class SearchResult:
    algorithm: str
    found: bool
    path: list
    cost: float
    nodes_explored: int
    time_ms: float
    explored: list = field(default_factory=list)

    @property
    def path_length(self):
        return max(len(self.path) - 1, 0)


def path_cost(graph, path):
    return round(sum(graph[u][v]["cost"] for u, v in zip(path, path[1:])), 3)


def _path(parent, goal):
    out, n = [], goal
    while n is not None:
        out.append(n)
        n = parent[n]
    return out[::-1]


def _result(name, graph, parent, goal, explored, t0):
    found = goal in parent
    path = _path(parent, goal) if found else []
    return SearchResult(name, found, path, path_cost(graph, path) if found else float("inf"),
                        len(explored), (time.perf_counter() - t0) * 1000, explored)


def bfs(graph, start, goal):
    """Queue (FIFO): expands level by level -> fewest hops, ignores cost."""
    t0 = time.perf_counter()
    parent, frontier, explored = {start: None}, deque([start]), []
    while frontier:
        n = frontier.popleft()
        explored.append(n)
        if n == goal:
            break
        for nb in sorted(graph[n]):
            if nb not in parent:
                parent[nb] = n
                frontier.append(nb)
    return _result("BFS", graph, parent, goal, explored, t0)


def dfs(graph, start, goal):
    """Stack (LIFO): dives deep first -> finds *a* path, often long and costly."""
    t0 = time.perf_counter()
    parent, visited, explored, stack = {}, set(), [], [(start, None)]
    while stack:
        n, par = stack.pop()
        if n in visited:
            continue
        visited.add(n)
        parent[n] = par
        explored.append(n)
        if n == goal:
            break
        for nb in sorted(graph[n], reverse=True):
            if nb not in visited:
                stack.append((nb, n))
    return _result("DFS", graph, parent, goal, explored, t0)


def ucs(graph, start, goal):
    """Priority queue ordered by path cost g(n): always expands the cheapest frontier node."""
    t0 = time.perf_counter()
    best, parent, explored, tie = {start: 0.0}, {start: None}, [], 0
    pq = [(0.0, tie, start)]
    while pq:
        g, _, n = heapq.heappop(pq)
        if g > best[n]:
            continue                      # stale queue entry
        explored.append(n)
        if n == goal:
            break
        for nb in sorted(graph[n]):
            ng = g + graph[n][nb]["cost"]
            if ng < best.get(nb, float("inf")):
                best[nb], parent[nb] = ng, n
                tie += 1
                heapq.heappush(pq, (ng, tie, nb))
    return _result("UCS", graph, parent, goal, explored, t0)


def make_heuristic(graph, goal):
    """h(n) = min_edge_cost * hops(n, goal); hop counts come from a BFS outwards from the goal."""
    min_cost = min(d["cost"] for _, _, d in graph.edges(data=True))
    hops, q = {goal: 0}, deque([goal])
    while q:
        n = q.popleft()
        for nb in graph[n]:
            if nb not in hops:
                hops[nb] = hops[n] + 1
                q.append(nb)
    return lambda n: hops.get(n, 0) * min_cost


def astar(graph, start, goal):
    """Priority queue ordered by f(n) = g(n) + h(n)."""
    t0 = time.perf_counter()
    h = make_heuristic(graph, goal)
    best, parent, explored, tie = {start: 0.0}, {start: None}, [], 0
    pq = [(h(start), tie, start)]
    while pq:
        _, _, n = heapq.heappop(pq)
        g = best[n]
        if n in explored:
            continue
        explored.append(n)
        if n == goal:
            break
        for nb in sorted(graph[n]):
            ng = g + graph[n][nb]["cost"]
            if ng < best.get(nb, float("inf")):
                best[nb], parent[nb] = ng, n
                tie += 1
                heapq.heappush(pq, (ng + h(nb), tie, nb))
    return _result("A*", graph, parent, goal, explored, t0)


ALGORITHMS = {"BFS": bfs, "DFS": dfs, "UCS": ucs, "A*": astar}


def compare_algorithms(graph, start, goal, repeats=30):
    """Run all four; time is the mean over `repeats` runs (single runs are microseconds)."""
    results = {}
    for name, fn in ALGORITHMS.items():
        r = fn(graph, start, goal)
        r.time_ms = sum(fn(graph, start, goal).time_ms for _ in range(repeats)) / repeats
        results[name] = r
    return results
