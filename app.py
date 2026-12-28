"""SENTINEL AI Lite - simulated SOC.  Run:  streamlit run app.py"""
import streamlit as st

from dashboard import detection, overview, response_center
from dashboard.state import get_ctx, init_session

st.set_page_config(page_title="SENTINEL AI Lite", page_icon="🛡️", layout="wide")
ctx = get_ctx()
init_session(ctx)

st.sidebar.title("🛡️ SENTINEL AI Lite")
st.sidebar.caption("Simulated SOC - all data is synthetic.")
page = st.sidebar.radio("Page", ["Overview + Live Monitor", "Detection + Investigation", "Response Center"])
if st.sidebar.button("Reset simulation data"):
    ctx.db.reset_runtime()
    st.session_state.buffer = st.session_state.buffer.iloc[0:0]
    st.session_state.last_alloc = None
    st.session_state.running = False
    st.rerun()

{"Overview + Live Monitor": overview, "Detection + Investigation": detection, "Response Center": response_center}[page].render(ctx)
