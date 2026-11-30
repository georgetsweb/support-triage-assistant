"""Web API for the triage pipeline.

Run from the project root:  uvicorn src.api:app --reload
Then open http://127.0.0.1:8000/docs to try it in the browser.
"""

import json
import sqlite3
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent  # noqa: E402
import classifier  # noqa: E402
import pipeline  # noqa: E402

app = FastAPI(title="Support Ticket Triage", description="Classify, route and draft replies for support tickets.")


class TicketIn(BaseModel):
    message: str = Field(min_length=3, max_length=5000, examples=["you charged my card twice this month!!!"])
    draft_reply: bool = True


class TicketOut(BaseModel):
    id: int
    created_at: str
    message: str
    category: str
    confidence: float | None
    classified_by: str
    team: str
    reply: str | None
    sources: list[str]
    needs_review: bool
    cost_usd: float
    seconds: float


class AgentTicketIn(BaseModel):
    message: str = Field(min_length=3, max_length=5000, examples=["where is my order 48213?? its been a week"])


class AgentTicketOut(TicketOut):
    escalated: bool
    steps: list[dict]  # every tool the agent called, in order, with its input and (shortened) result


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/tickets", response_model=TicketOut, status_code=201)
def create_ticket(ticket: TicketIn):
    """Classify the ticket, route it to a team, draft a reply, and store the result."""
    return pipeline.process_ticket(ticket.message, draft=ticket.draft_reply)


@app.post("/agent/tickets", response_model=AgentTicketOut, status_code=201)
def create_ticket_with_agent(ticket: AgentTicketIn):
    """Route with the cascade, then let the AI agent look up the order, search the help articles,
    escalate if needed, and draft a reply. Stored like any other ticket."""
    return agent.run_agent(ticket.message)


def query(sql, params=()):
    """Run a query on the processed_tickets table and return rows as dicts."""
    with sqlite3.connect(classifier.DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []  # no ticket processed yet, so the table doesn't exist
    return [{**dict(r), "sources": json.loads(r["sources"]), "needs_review": bool(r["needs_review"])} for r in rows]


@app.get("/tickets", response_model=list[TicketOut])
def list_tickets(limit: int = 20):
    """The most recently processed tickets, newest first."""
    return query("SELECT * FROM processed_tickets ORDER BY id DESC LIMIT ?", (limit,))


@app.get("/tickets/{ticket_id}", response_model=TicketOut)
def get_ticket(ticket_id: int):
    rows = query("SELECT * FROM processed_tickets WHERE id = ?", (ticket_id,))
    if not rows:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return rows[0]
