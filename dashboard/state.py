"""Shared Streamlit state: one cached SentinelContext (DB + models + solved MDP) and per-session live data."""
import pandas as pd
import streamlit as st

import config
from ml.train import predict
from pipeline import SentinelContext, run_pipeline
from simulation.scenario import intrusion_scenario
from simulation.traffic import TrafficGenerator

BUFFER = 600


@st.cache_resource(show_spinner="Training ML models (first run only, ~10 s)...")
def get_ctx():
    config.DB_PATH.parent.mkdir(exist_ok=True)
    return SentinelContext(db_path=config.DB_PATH)


def init_session(ctx):
    ss = st.session_state
    ss.setdefault("running", False)
    ss.setdefault("mode", "manual")
    ss.setdefault("model", config.DEFAULT_MODEL)
    ss.setdefault("buffer", pd.DataFrame())
    ss.setdefault("gen", TrafficGenerator(ctx.devices, seed=config.SEED))
    ss.setdefault("last_alloc", None)
    ss.setdefault("search", None)
    ss.setdefault("demo_meta", None)


def live_tick(ctx):
    """One live tick: generate flows (blocked sources dropped), score them, store them, analyse if needed."""
    ss = st.session_state
    batch = ss.gen.next_batch(blocked_ips=ctx.db.blocked_ips())
    if batch.empty:
        return
    batch = pd.concat([batch, predict(ctx.bundle, ss.model, batch)], axis=1)
    ctx.db.add_flows(batch, "live")
    ss.buffer = pd.concat([ss.buffer, batch]).tail(BUFFER).reset_index(drop=True)
    new = set(batch[batch.attack_prob >= config.ATTACK_THRESHOLD].src_ip)
    unseen = [ip for ip in new if ip in ctx.by_ip and not ctx.db.active_incident_for(ctx.by_ip[ip]["name"])]
    if unseen:
        res = run_pipeline(ctx, ss.buffer, mode=ss.mode, model=ss.model, store_flows=False, run_id="live")
        if res.allocation:
            ss.last_alloc = res.allocation


def run_demo(ctx):
    """Reset data, replay the scripted intrusion and run the whole pipeline."""
    ss = st.session_state
    ctx.db.reset_runtime()
    flows, meta = intrusion_scenario(ctx.devices)
    res = run_pipeline(ctx, flows, mode=ss.mode, model=ss.model)
    ss.buffer = pd.concat([flows, predict(ctx.bundle, ss.model, flows)], axis=1).tail(BUFFER)
    ss.last_alloc, ss.demo_meta = res.allocation, meta
    return res, meta
