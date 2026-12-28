"""Page 2: detection (ML) + investigation (graph search)."""
import pandas as pd
import plotly.express as px
import streamlit as st

import config
from algorithms.search import compare_algorithms
from investigation.graph import network_figure
from ml.train import predict


def render(ctx):
    b = ctx.bundle
    st.header("Detection")
    st.caption(f"Simulated flows. Train {b['n_train']} / test {b['n_test']} rows (stratified). Class counts: {b['class_counts']}. "
               "Metrics are computed on the held-out test split.")
    st.dataframe(b["metrics"].style.format({c: "{:.3f}" for c in b["metrics"].columns if c != "model"}),
                 width="stretch", hide_index=True)
    cols = st.columns(3)
    for col, name in zip(cols, b["models"]):
        fig = px.imshow(b["confusion"][name], x=b["classes"], y=b["classes"], text_auto=True, aspect="auto",
                        labels=dict(x="predicted", y="true"), title=name, color_continuous_scale="Reds", template="plotly_dark")
        fig.update_layout(height=300, margin=dict(l=5, r=5, t=40, b=5), coloraxis_showscale=False)
        col.plotly_chart(fig, width="stretch")

    st.subheader("Prediction probabilities")
    model = st.selectbox("Model", list(b["models"]), index=list(b["models"]).index(st.session_state.model))
    st.session_state.model = model
    src = st.session_state.buffer if len(st.session_state.buffer) else b["test_flows"]
    sample = src.drop(columns=[c for c in src if c.startswith("p_") or c in ("attack_prob", "predicted_label")]).tail(15)
    out = predict(b, model, sample)
    st.dataframe(pd.concat([sample[["src_ip", "dst_ip", "dst_port", "label"]], out], axis=1).round(3),
                 width="stretch", hide_index=True)

    st.header("Investigation")
    sus_default = next((i["device_name"] for i in reversed(ctx.db.incidents())), "WS-07")
    ws = [n for n, d in ctx.graph.nodes(data=True) if d["dtype"] != "router"]
    crit = [n for n, d in ctx.graph.nodes(data=True) if d["critical"]]
    c1, c2 = st.columns(2)
    sus = c1.selectbox("Suspicious device", ws, index=ws.index(sus_default) if sus_default in ws else 0)
    tgt = c2.selectbox("Critical server", crit)
    if st.button("Run BFS / DFS / UCS / A*") or st.session_state.search is None:
        st.session_state.search = (sus, tgt, compare_algorithms(ctx.graph, sus, tgt))
    s, t, res = st.session_state.search
    table = pd.DataFrame([dict(algorithm=n, time_ms=r.time_ms, nodes_explored=r.nodes_explored, path_cost=r.cost,
                               path_length=r.path_length, path=" > ".join(r.path)) for n, r in res.items()])
    st.dataframe(table.style.format({"time_ms": "{:.4f}", "path_cost": "{:.2f}"}), width="stretch", hide_index=True)
    st.caption("UCS and A* are cost-optimal; BFS minimises hops; DFS just finds some path. "
               "A* heuristic = min link cost × hop distance to goal (admissible & consistent).")
    alg = st.radio("Draw path of", list(res), horizontal=True, index=3)
    st.plotly_chart(network_figure(ctx.graph, ctx.pos, suspicious=s, path=res[alg].path,
                                   title=f"{alg}: {s} → {t}  (red ring = critical servers, amber = path)"),
                    width="stretch")
