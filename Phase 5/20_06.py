# 20_06.py - run with: streamlit run "Phase 5/20_06.py"
from collections import defaultdict, deque
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import sqlite3
import time
import pandas as pd
import streamlit as st

st.set_page_config(page_title="GenAI Metrics", page_icon="📊", layout="wide")
st.title("📊 GenAI System Metrics (Module 20.6)")


@dataclass
class MetricsStore:
    latencies: deque = field(default_factory=lambda: deque(maxlen=500))
    token_costs: deque = field(default_factory=lambda: deque(maxlen=500))
    eval_scores: dict = field(default_factory=lambda: defaultdict(list))
    request_count: int = 0
    error_count: int = 0


@st.cache_resource
def get_metrics() -> MetricsStore:
    store = MetricsStore()
    rng = random.Random(42)

    # Simulate historical baseline data from Module 20.6
    for _ in range(200):
        store.latencies.append(max(50.0, rng.gauss(450, 80)))
        store.token_costs.append(max(0.0001, rng.gauss(0.004, 0.001)))
        store.eval_scores["faithfulness"].append(min(1.0, max(0.0, rng.gauss(0.85, 0.08))))
        store.eval_scores["answer_relevance"].append(min(1.0, max(0.0, rng.gauss(0.88, 0.06))))
        store.eval_scores["hallucination"].append(min(1.0, max(0.0, rng.gauss(0.92, 0.05))))

    store.request_count = 1420
    store.error_count = 12

    # Merge real local logs from ai_backend/interactions.db & baselines/eval_baseline.json if present
    base_dir = Path(__file__).resolve().parent / "ai_backend"
    db_path = base_dir / "interactions.db"
    if db_path.exists():
        try:
            with sqlite3.connect(str(db_path)) as conn:
                rows = conn.execute("SELECT latency_ms, tokens FROM interactions").fetchall()
                for lat, tok in rows:
                    if lat is not None:
                        store.latencies.append(float(lat))
                    if tok is not None:
                        # Estimasi ekuivalen biaya token (~.000002/token)
                        store.token_costs.append(max(0.00001, float(tok) * 0.000002))
                    store.request_count += 1
        except Exception:
            pass

    baseline_path = base_dir / "baselines" / "eval_baseline.json"
    if baseline_path.exists():
        try:
            bdata = json.loads(baseline_path.read_text(encoding="utf-8"))
            summary = bdata.get("summary", {})
            for m in ("faithfulness", "answer_relevance", "hallucination"):
                if m in summary:
                    store.eval_scores[m].append(float(summary[m]))
        except Exception:
            pass

    return store


metrics = get_metrics()

# ── KPI row ───────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
latencies = list(metrics.latencies)
costs = list(metrics.token_costs)
k1.metric("Total Requests", f"{metrics.request_count:,}")
k2.metric("Error Rate", f"{metrics.error_count / max(metrics.request_count, 1):.1%}")
k3.metric("Avg Latency", f"{sum(latencies)/len(latencies):.0f}ms")
k4.metric("Avg Cost/Request", f"")

st.divider()

# ── Latency distribution & Eval scores ────────────────────────────────────────
col_lat, col_eval = st.columns(2)

with col_lat:
    st.subheader("Latency Distribution (ms)")
    sorted_lat = sorted(latencies)
    n = len(sorted_lat)
    st.write(
        f"P50: **{sorted_lat[n//2]:.0f}ms** | "
        f"P95: **{sorted_lat[int(n*0.95)]:.0f}ms** | "
        f"P99: **{sorted_lat[int(n*0.99)]:.0f}ms**"
    )
    bucket_df = (
        pd.DataFrame({"latency_ms": sorted_lat})
        .assign(bucket=lambda df: (df["latency_ms"] // 50) * 50)
        .groupby("bucket")
        .size()
    )
    st.bar_chart(bucket_df)

with col_eval:
    st.subheader("Evaluation Scores (LLM-as-judge)")
    for metric, values in metrics.eval_scores.items():
        avg = sum(values) / len(values)
        colour = "🟢" if avg >= 0.8 else "🟡" if avg >= 0.6 else "🔴"
        st.progress(min(max(avg, 0.0), 1.0), text=f"{colour} {metric}: {avg:.3f}")

st.divider()

# ── Cost over time ────────────────────────────────────────────────────────────
st.subheader("Cost per Request (rolling)")
cost_df = pd.DataFrame({"cost_usd": costs}).rolling(20).mean().dropna()
st.line_chart(cost_df)

# ── Live refresh ──────────────────────────────────────────────────────────────
if st.button("Refresh metrics"):
    st.cache_resource.clear()
    st.rerun()
st.caption(f"Last updated: {time.strftime('%H:%M:%S')}")
