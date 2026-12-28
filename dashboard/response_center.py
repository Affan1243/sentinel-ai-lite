"""Page 3: response center - incidents, risk, rules, MDP, allocation, approvals, history, report."""
import json
import pandas as pd
import plotly.express as px
import streamlit as st

import config
from pipeline import allocate
from response.report import build_report, build_timeline


def render(ctx):
    db, ss = ctx.db, st.session_state
    incs = db.incidents()
    st.header("Response Center")
    c1, c2 = st.columns([1, 2])
    ss.mode = c1.radio("Response mode", ["manual", "autonomous"], horizontal=True, index=["manual", "autonomous"].index(ss.mode),
                       help="manual: restrict/isolate wait for approval. autonomous: executed at once (safety rule still applies).")
    c2.caption(f"Safety rule: isolate only if Bayesian risk ≥ {config.BAYES_ISOLATE_THRESHOLD} or an analyst approves.")
    if not incs:
        st.info("No incidents yet. Run the intrusion demo on the Overview page.")
        return
    st.dataframe(pd.DataFrame(incs)[["id", "device_name", "severity", "status", "priority_score", "ml_prob", "bayes_risk",
                                     "mdp_state", "final_action", "analyst", "slot"]].style.format({"ml_prob": "{:.2f}", "bayes_risk": "{:.4f}"}),
                 width="stretch", hide_index=True)
    iid = st.selectbox("Incident", [i["id"] for i in incs], format_func=lambda i: f"#{i} - {db.incident(i)['device_name']}")
    inc = db.incident(iid)
    d = inc["details"]

    t1, t2, t3, t4, t5, t6 = st.tabs(["Risk & rules", "MDP decision", "Analysts", "Actions", "Timeline", "Report"])
    with t1:
        st.metric("P(compromised)", f"{inc['bayes_risk']:.4f}")
        st.dataframe(pd.DataFrame(d.get("bayes_steps", [])), width="stretch", hide_index=True)
        st.caption("Naive-Bayes style sequential updates; assumes independent evidence and hand-chosen simulated likelihoods.")
        st.subheader("Rules fired")
        for r in inc["rules"]:
            st.markdown(f"**{r['rule']}** (+{r['priority']}) - {r['description']}  \n_why:_ {r['why']}")
    with t2:
        st.write(f"State **{inc['mdp_state']}** → policy action **{inc['mdp_action']}** → final action **{inc['final_action']}**")
        if d.get("safety_note"):
            st.info(d["safety_note"])
        st.dataframe(pd.DataFrame([d.get("q_values", {})]), hide_index=True, width="stretch")
        with st.expander("MDP model: policy, reward table, value-iteration convergence"):
            sol = ctx.solution
            st.write(f"γ = {ctx.mdp.gamma}; converged in {sol['iterations']} iterations")
            st.dataframe(pd.DataFrame({"state": list(sol["policy"]), "optimal action": list(sol["policy"].values()),
                                       "V(s)": sol["V"].round(2)}), hide_index=True)
            st.dataframe(ctx.mdp.reward_table())
            st.plotly_chart(px.line(y=sol["deltas"], log_y=True, template="plotly_dark", height=250,
                                    labels=dict(x="iteration", y="max |ΔV|")), width="stretch")
    with t3:
        open_rows = db.incidents(["open", "pending_approval"]) or incs
        alloc = ss.last_alloc if ss.last_alloc and {i["id"] for i in open_rows} == {i["id"] for i in ss.last_alloc["problem"].incidents} else allocate(ctx, open_rows)
        ss.last_alloc = alloc
        met = pd.DataFrame(alloc["metrics"]).T
        st.dataframe(met, width="stretch")
        st.caption("weighted_delay = Σ severity weight × (slot×30 min + analyst response time); unassigned incidents are charged a queue penalty.")
        names = [a["name"] for a in ctx.analysts]
        rows = []
        for m in ("greedy", "csp", "ga"):
            for i in alloc["problem"].incidents:
                v = alloc[m][i["id"]]
                rows.append(dict(method=m, incident=i["id"], severity=i["severity"], skill=i["skill"],
                                 analyst=names[v[0]] if v else "-", slot=v[1] if v else "-"))
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=260)
        st.line_chart(pd.Series(alloc["ga_history"], name="GA best fitness"))
    with t4:
        for a in db.actions(iid):
            if a["status"] == "pending":
                cc = st.columns([4, 1, 1])
                cc[0].warning(f"#{a['id']} PENDING {a['action']} on {a['asset']} - {a['reason']}")
                if cc[1].button("Approve", key=f"ap{a['id']}"):
                    ctx.responder.approve(a["id"]); st.rerun()
                if cc[2].button("Reject", key=f"rj{a['id']}"):
                    ctx.responder.reject(a["id"]); st.rerun()
            elif a["status"] == "executed" and a["action"] in ("restrict_connection", "isolate_device", "block_ip"):
                cc = st.columns([5, 1])
                cc[0].success(f"#{a['id']} EXECUTED {a['action']} on {a['asset']}")
                if cc[1].button("Restore", key=f"rv{a['id']}"):
                    ctx.responder.revert(a["id"]); st.rerun()
        st.write("Analyst manual action:")
        mc = st.columns(3)
        for col, act in zip(mc, ("restrict", "isolate", "investigate")):
            if col.button(act.capitalize(), key=f"m_{act}"):
                ctx.responder.manual_action(iid, inc["device_name"], act); st.rerun()
        st.subheader("Action history (all incidents)")
        h = db.df("SELECT * FROM response_actions ORDER BY id DESC")
        st.dataframe(h, width="stretch", hide_index=True)
    with t5:
        tl = build_timeline(db, iid)
        tl["t"] = pd.to_datetime(tl["time"])
        st.plotly_chart(px.scatter(tl, x="t", y="source", color="source", hover_name="event", template="plotly_dark", height=280),
                        width="stretch")
        st.dataframe(tl[["time", "source", "event"]], width="stretch", hide_index=True)
    with t6:
        rep = build_report(db, iid)
        st.code(rep, language=None)
        st.download_button("Download report", rep, file_name=f"incident_{iid}.txt")
    with st.expander("Investigation history (rule log)"):
        st.dataframe(db.df("SELECT timestamp, src_ip, details FROM network_events WHERE event_type='rule' ORDER BY id DESC"),
                     width="stretch", hide_index=True)
