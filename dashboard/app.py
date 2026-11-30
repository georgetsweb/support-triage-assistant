"""Streamlit dashboard: try a ticket, compare the models, explore the ticket data.

Run from the project root:  streamlit run dashboard/app.py
"""

import sqlite3
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import agent  # noqa: E402
import classifier  # noqa: E402
import pipeline  # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"  # one colour per series: clean, messy

st.set_page_config(page_title="Support Ticket Triage", layout="wide")


@st.cache_data
def query(sql, params=()):
    with sqlite3.connect(classifier.DB_PATH) as conn:
        return pd.read_sql(sql, conn, params=params)


st.title("Support Ticket Triage")
st.caption("Classify, route and draft replies for customer support tickets. "
           "Built on the public, synthetic Bitext dataset; no real customer data.")

try_tab, perf_tab, data_tab = st.tabs(["Try a ticket", "Model performance", "Ticket data"])

# ---------- Try a ticket ----------
with try_tab:
    st.write(f"The ML model answers when it's at least {pipeline.THRESHOLD:.0%} confident; "
             "otherwise Claude Haiku decides. Claude Opus drafts the reply from the help articles.")
    example = "hi, my bank says the transaction was blocked?? i really need this order"
    message = st.text_area("Customer message", example)
    mode = st.radio("How to handle it", ["Workflow: fixed steps", "AI agent: chooses its own tools"],
                    horizontal=True,
                    help="The agent can look up orders (try order 48213, 50122 or 47302), search the help "
                         "articles and escalate to a human. Runs on Claude Haiku, about $0.001 per ticket.")
    use_agent = mode.startswith("AI agent")
    draft = use_agent or st.checkbox("Draft a reply (about $0.01 per ticket)", value=True)
    if st.button("Process ticket", type="primary") and message.strip():
        with st.spinner("The agent is working..." if use_agent else "Classifying, routing and drafting..."):
            t = agent.run_agent(message) if use_agent else pipeline.process_ticket(message, draft=draft)
        cols = st.columns(2)
        cols[0].metric("Category", t["category"])
        cols[1].metric("Cost", f"${t['cost_usd']:.4f}")
        confidence = f" (ML confidence {t['confidence']:.0%})" if t["confidence"] is not None else ""
        st.markdown(f"**Routed to:** {t['team']}  \n**Decided by:** {t['classified_by']}{confidence}")
        if t.get("escalated"):
            st.error("Escalated to a senior agent.")
        elif t["needs_review"]:
            st.warning("Flagged for human review before anything is sent.")
        if t.get("steps"):
            st.subheader("What the agent did")
            for number, step in enumerate(t["steps"], 1):
                details = ", ".join(f"{k}: {v}" for k, v in step["input"].items() if k != "reply")
                st.markdown(f"{number}. **{step['tool']}** {details}")
        if t["reply"]:
            st.subheader("Draft reply")
            st.markdown(t["reply"])
        query.clear()

    history = query("SELECT * FROM sqlite_master WHERE name = 'processed_tickets'")
    if len(history):
        st.subheader("Recently processed")
        st.dataframe(query("""SELECT id, created_at, message, category, team, classified_by, needs_review, cost_usd
                              FROM processed_tickets ORDER BY id DESC LIMIT 20"""), hide_index=True)

# ---------- Model performance ----------
with perf_tab:
    preds = query("SELECT method, dataset, predicted = true_category AS correct, cost_usd, seconds FROM predictions")
    if preds.empty:
        st.info("Run `python src/llm_classifier.py` to compare the models.")
    else:
        acc = preds.pivot_table(index="method", columns="dataset", values="correct", aggfunc="mean") * 100
        acc = acc.rename(columns={"clean": "Clean tickets", "messy": "Messy tickets"}).reset_index()
        st.subheader("Accuracy: clean vs messy tickets (%)")
        st.bar_chart(acc, x="method", y=["Clean tickets", "Messy tickets"], color=[BLUE, ORANGE],
                     stack=False, horizontal=True, x_label="", y_label="Accuracy (%)")

        summary = preds.groupby("method").agg(cost=("cost_usd", "mean"), seconds=("seconds", "median"))
        summary = acc.set_index("method").join(summary)
        summary["Cost per 1,000 tickets ($)"] = summary.pop("cost") * 1000
        summary = summary.rename(columns={"seconds": "Median seconds per ticket"})
        st.dataframe(summary.round(3), column_config={c: st.column_config.NumberColumn(format="%.2f")
                                                      for c in summary.columns})
        st.caption("Clean: 200 test tickets in the dataset's own style. Messy: 44 hand-written realistic tickets. "
                   "The pipeline combines ML and Haiku: 100% clean, 95.5% messy, about $0.05 per 1,000 tickets.")
    img = ROOT / "docs" / "img" / "confusion_matrix.png"
    if img.exists():
        st.subheader("Where the ML model makes mistakes (test set)")
        st.image(str(img), width=650)

# ---------- Ticket data ----------
with data_tab:
    volume = query("SELECT category, COUNT(*) AS tickets FROM tickets GROUP BY category ORDER BY tickets DESC")
    cols = st.columns(3)
    cols[0].metric("Tickets", f"{volume['tickets'].sum():,}")
    cols[1].metric("Categories", len(volume))
    cols[2].metric("Intents", int(query("SELECT COUNT(DISTINCT intent) AS n FROM tickets")["n"][0]))
    st.subheader("Tickets by category")
    st.bar_chart(volume, x="category", y="tickets", color=BLUE, horizontal=True, sort="-tickets",
                 x_label="", y_label="Tickets")
    st.subheader("Example tickets")
    category = st.selectbox("Category", volume["category"])
    st.dataframe(query("SELECT message, intent FROM tickets WHERE category = ? LIMIT 10", (category,)),
                 hide_index=True, use_container_width=True)
