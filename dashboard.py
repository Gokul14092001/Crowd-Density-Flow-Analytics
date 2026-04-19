"""
Streamlit operator dashboard.
Run: streamlit run dashboard.py
"""
import json
import time
from pathlib import Path
import pandas as pd
import streamlit as st

LOG_PATH = "output_files/events.jsonl"
BENCH_PATH = "output_files/benchmark.json"

st.set_page_config(page_title="Crowd Analytics Dashboard", layout="wide")
st.title("Crowd Analytics — Operator Dashboard")

@st.cache_data(ttl=3)
def load_events():
    p = Path(LOG_PATH)
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame()
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return pd.DataFrame(rows)

df = load_events()

# KPIs
c1, c2, c3 = st.columns(3)
c1.metric("Total Alerts", len(df))
c2.metric("Zones Triggered", df["zone_name"].nunique() if not df.empty else 0)
bench = json.loads(Path(BENCH_PATH).read_text()) if Path(BENCH_PATH).exists() else {}
c3.metric("Avg FPS", bench.get("avg_fps", "—"))

st.divider()

if df.empty:
    st.info("No alerts yet. Run main.py to start the pipeline.")
else:
    df["time"] = df["timestamp"].apply(lambda t: f"{t:.2f}s")
    st.subheader("Alerts over time")
    st.line_chart(df.groupby(["time", "zone_name"]).size().unstack(fill_value=0))

    st.subheader("Recent alerts")
    st.dataframe(df[["time","zone_name","measured_count","threshold"]]
                   .sort_values("time", ascending=False).head(30),
                 use_container_width=True)

# Auto-refresh every 3 s
time.sleep(3)
st.rerun()
