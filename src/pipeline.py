"""End to end for one ticket: classify -> route to a team -> draft a reply -> store the result.

Classification is a cascade:
  1. The ML model (free, instant) predicts a category with a confidence.
  2. If confidence >= THRESHOLD, we trust it. On clean test tickets that's 98% of tickets, at 100% accuracy.
  3. Otherwise Claude Haiku decides (about $0.00007 per ticket). That catches 95% of the ML model's mistakes.

Run from the project root:  python src/pipeline.py   (prints how the cascade scores on the test sets; no API cost)
"""

import json
import sqlite3
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent))
import classifier  # noqa: E402
import llm  # noqa: E402
import llm_classifier  # noqa: E402
import rag  # noqa: E402

THRESHOLD = 0.6  # chosen from measured data: see docs/INTERVIEW_NOTES.md, Session 4

TEAMS = {
    "ACCOUNT": "Accounts & Access",
    "ORDER": "Orders & Delivery",
    "DELIVERY": "Orders & Delivery",
    "SHIPPING": "Orders & Delivery",
    "PAYMENT": "Billing & Payments",
    "INVOICE": "Billing & Payments",
    "CANCEL": "Billing & Payments",
    "REFUND": "Returns & Refunds",
    "CONTACT": "Customer Care",
    "FEEDBACK": "Customer Care",
    "SUBSCRIPTION": "Customer Care",
}


def classify(message):
    """Returns (category, confidence or None, who decided, cost in $)."""
    category, confidence = classifier.predict(message)
    if confidence >= THRESHOLD:
        return category, confidence, "ML model", 0.0
    try:
        llm_category, cost = llm_classifier.classify_claude(message, llm.HAIKU)
        if llm_category:
            return llm_category, None, "Claude Haiku 5.5", cost
    except anthropic.AnthropicError:
        pass  # no API key, API down or no credit: fall back to the ML guess and flag it for a human
    return category, confidence, "ML model (low confidence, LLM unavailable)", 0.0


def process_ticket(message, draft=True):
    """Classify, route, optionally draft a reply, store everything, and return it as a dict."""
    start = time.perf_counter()
    category, confidence, classified_by, cost = classify(message)

    reply, sources, sources_valid = None, [], False
    if draft:
        try:
            result = rag.draft_reply(message)
            reply, sources, sources_valid = result["reply"], result["sources"], result.get("sources_valid", False)
            cost += result["cost"]
        except anthropic.AnthropicError:
            pass  # no draft; an agent writes the reply

    ticket = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "message": message,
        "category": category,
        "confidence": confidence,
        "classified_by": classified_by,
        "team": TEAMS[category],
        "reply": reply,
        "sources": sources,
        # A human should look first if we couldn't use the LLM, or the draft is missing or cites unknown articles
        "needs_review": "unavailable" in classified_by or (draft and not sources_valid),
        "cost_usd": round(cost, 6),
        "seconds": round(time.perf_counter() - start, 2),
    }
    save(ticket)
    return ticket


def save(ticket):
    with sqlite3.connect(classifier.DB_PATH) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS processed_tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, message TEXT, category TEXT,
            confidence REAL, classified_by TEXT, team TEXT, reply TEXT, sources TEXT,
            needs_review INTEGER, cost_usd REAL, seconds REAL)""")
        cursor = conn.execute(
            """INSERT INTO processed_tickets (created_at, message, category, confidence, classified_by, team,
               reply, sources, needs_review, cost_usd, seconds) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (ticket["created_at"], ticket["message"], ticket["category"], ticket["confidence"],
             ticket["classified_by"], ticket["team"], ticket["reply"], json.dumps(ticket["sources"]),
             int(ticket["needs_review"]), ticket["cost_usd"], ticket["seconds"]))
        ticket["id"] = cursor.lastrowid


def evaluate_cascade():
    """Score the cascade on both test sets, reusing stored Session 3 predictions (no new API calls)."""
    import joblib
    import pandas as pd

    # Safe: only loads the model we trained ourselves (see classifier.py)
    model = joblib.load(classifier.MODEL_PATH)
    with sqlite3.connect(classifier.DB_PATH) as conn:
        haiku = pd.read_sql("SELECT dataset, message, predicted FROM predictions WHERE method = ?",
                            conn, params=("Claude Haiku 5.5",))
    for dataset, df in llm_classifier.test_sets().items():
        proba = model.predict_proba(df["message"])
        ml_pred = model.classes_[proba.argmax(axis=1)]
        haiku_answers = haiku[haiku["dataset"] == dataset].set_index("message")["predicted"]
        llm_pred = df["message"].map(haiku_answers)
        use_ml = proba.max(axis=1) >= THRESHOLD
        final = [m if u else h for m, h, u in zip(ml_pred, llm_pred, use_ml, strict=True)]
        accuracy = (pd.Series(final, index=df.index) == df["category"]).mean()
        print(f"{dataset:>5}: cascade accuracy {accuracy:.1%}, sent to LLM {1 - use_ml.mean():.1%} "
              f"-> about ${(1 - use_ml.mean()) * 0.07:.3f} per 1,000 tickets")


if __name__ == "__main__":
    evaluate_cascade()
