from algorithms.search import astar, bfs, dfs, ucs, compare_algorithms
from simulation.network import build_devices, build_graph, build_links

G = build_graph(build_devices(), build_links(build_devices()))
WS = [n for n, d in G.nodes(data=True) if d["dtype"] == "workstation"]
CRIT = [n for n, d in G.nodes(data=True) if d["critical"]]


def test_ucs_and_astar_same_optimal_cost():
    for s in WS:
        for t in CRIT:
            assert abs(ucs(G, s, t).cost - astar(G, s, t).cost) < 1e-9


def test_astar_not_worse_than_ucs_on_nodes_and_bfs_fewest_hops():
    for s in WS:
        r = compare_algorithms(G, s, "SRV-DB", repeats=1)
        assert r["A*"].nodes_explored <= r["UCS"].nodes_explored
        assert r["BFS"].path_length <= min(x.path_length for x in r.values())
        assert all(x.found and x.path[0] == s and x.path[-1] == "SRV-DB" for x in r.values())
