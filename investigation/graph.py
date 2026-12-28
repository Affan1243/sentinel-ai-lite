"""Plotly drawing of the network graph with suspicious device and search path highlighted."""
import networkx as nx
import plotly.graph_objects as go


def layout(graph, seed=7):
    return nx.spring_layout(graph, seed=seed, k=0.45, iterations=120)


def network_figure(graph, pos, suspicious=None, path=None, title=""):
    path_edges = {frozenset(e) for e in zip(path or [], (path or [])[1:])}
    fig = go.Figure()
    for hl, color, width in ((False, "#5b6478", 1), (True, "#ffb000", 5)):
        xs, ys = [], []
        for u, v in graph.edges():
            if (frozenset((u, v)) in path_edges) == hl:
                xs += [pos[u][0], pos[v][0], None]
                ys += [pos[u][1], pos[v][1], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=width),
                                 hoverinfo="none", showlegend=False))
    style = {"router": ("#4ea1ff", "square"), "server": ("#3ddc97", "diamond"), "workstation": ("#a0a8b8", "circle")}
    for dtype, (color, sym) in style.items():
        names = [n for n, d in graph.nodes(data=True) if d["dtype"] == dtype and n != suspicious]
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in names], y=[pos[n][1] for n in names], mode="markers+text", text=names,
            textposition="top center", textfont=dict(size=8), name=dtype,
            marker=dict(size=[18 if graph.nodes[n]["critical"] else 12 for n in names], color=color, symbol=sym,
                        line=dict(width=[3 if graph.nodes[n]["critical"] else 0 for n in names], color="#ff4b4b")),
            hovertext=[f"{n} ({graph.nodes[n]['ip']})" for n in names], hoverinfo="text"))
    if suspicious:
        fig.add_trace(go.Scatter(x=[pos[suspicious][0]], y=[pos[suspicious][1]], mode="markers+text",
                                 text=[suspicious], textposition="top center", name="suspicious",
                                 marker=dict(size=22, color="#ff4b4b", symbol="x")))
    fig.update_layout(title=title, height=560, margin=dict(l=5, r=5, t=40, b=5), xaxis=dict(visible=False),
                      yaxis=dict(visible=False), template="plotly_dark", legend=dict(orientation="h"))
    return fig
