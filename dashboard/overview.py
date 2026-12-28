"""Page 1: overview + live monitor."""
import plotly.express as px
import streamlit as st

import config
from dashboard.state import live_tick, run_demo


def render(ctx):
    ss = st.session_state
    c1, c2, c3 = st.columns([1, 1, 2])
    if c1.button("⏸ Pause" if ss.running else "▶ Start live monitor", width="stretch"):
        ss.running = not ss.running
        st.rerun()
    if c2.button("🚨 Run intrusion demo", width="stretch", type="primary"):
        with st.spinner("Running full pipeline..."):
            res, meta = run_demo(ctx)
        st.success(f"Demo done: {res.n_flows} flows, {res.n_flagged} flagged, {len(res.incident_ids)} incidents "
                   f"(attacker {meta['attacker']}). Open the Response Center page.")
    c3.caption("Demo resets previous data, then replays: brute force → scan → large external transfer. "
               "Live monitor streams simulated traffic with random attack episodes.")
    st.fragment(run_every=2 if ss.running else None)(_panel)(ctx)


def _panel(ctx):
    ss = st.session_state
    if ss.running:
        live_tick(ctx)
    buf = ss.buffer
    inc = ctx.db.incidents()
    active = [i for i in inc if i["status"] in ("open", "pending_approval")]
    total = ctx.db.rows("SELECT COUNT(*) n FROM network_events WHERE event_type='flow'")[0]["n"]
    flagged = int((buf.attack_prob >= config.ATTACK_THRESHOLD).sum()) if len(buf) else 0
    m = st.columns(4)
    m[0].metric("Flows stored", total)
    m[1].metric("Flagged (window)", flagged)
    m[2].metric("Active threats", len(active))
    m[3].metric("Isolated/restricted", sum(d["status"] != "active" for d in ctx.db.devices()))
    st.caption(f"Status: {'🟢 running' if ss.running else '⏸ paused'}  |  data is SIMULATED")
    if buf.empty:
        st.info("No traffic yet - press Start or run the intrusion demo.")
        return
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Simulated traffic (latest)")
        show = buf.tail(25).iloc[::-1][["timestamp", "src_ip", "dst_ip", "dst_port", "protocol", "bytes",
                                         "failed_logins", "connections_per_min", "predicted_label", "attack_prob"]]
        st.dataframe(show.style.format({"attack_prob": "{:.2f}"}).apply(
            lambda r: ["background-color:#4a1c1c" if r.attack_prob >= config.ATTACK_THRESHOLD else "" for _ in r], axis=1),
            width="stretch", height=330)
    with right:
        st.subheader("Threat chart")
        b = buf.copy()
        b["minute"] = b.timestamp.str[:16]
        agg = b.groupby(["minute", "predicted_label"]).size().reset_index(name="flows")
        st.plotly_chart(px.bar(agg, x="minute", y="flows", color="predicted_label", template="plotly_dark", height=330,
                               color_discrete_map={"normal": "#4b5563", "brute_force": "#ff4b4b", "port_scan": "#ffb000",
                                                   "exfiltration": "#b455ff"}), width="stretch")
    if inc:
        st.subheader("Incidents")
        st.dataframe([{k: i[k] for k in ("id", "device_name", "severity", "status", "bayes_risk", "final_action", "analyst")}
                      for i in inc], width="stretch", hide_index=True)
