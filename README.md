# AI Customer Support Triage Assistant

![CI](https://github.com/georgetsweb/support-triage-assistant/actions/workflows/ci.yml/badge.svg)

Classifies incoming support tickets, routes them to the right team, and drafts a reply grounded in the help centre,
citing the articles it used. Built to answer a practical question: **where does AI actually save time in support
triage, and is an expensive LLM worth it compared with a simple ML model?**

![Try a ticket](docs/img/dashboard_try_ticket.jpg)

## The problem

Support agents read and route every ticket by hand before anyone can help the customer. That's slow, inconsistent
between agents, and grows with volume. Agents also retype answers that already exist in help articles.
More in [docs/BUSINESS_CASE.md](docs/BUSINESS_CASE.md).

## What it does

```
ticket ──> ML model ──(confident?)──yes──> category ──> team ──> draft reply (RAG) ──> stored in SQLite
              │                                ▲
              └──────────no──> Claude Haiku ───┘
```

1. **Classify.** A TF-IDF + logistic regression model (trained in 5 seconds on a CPU) answers when it's at least
   60% confident. Otherwise Claude Haiku decides.
2. **Route.** Each of the 11 categories maps to one of 5 teams.
3. **Draft a reply.** RAG: find the 3 most relevant of 22 help articles with local embeddings, then Claude Opus
   writes a reply using only those articles and lists its sources. Code checks the citations are real.
4. **Store and flag.** Every result goes into SQLite; tickets are flagged for human review if the LLM was
   unavailable or the draft cites an unknown source.

Available as a REST API (`POST /tickets`) and a Streamlit dashboard.

**AI agent mode** (`POST /agent/tickets`, or the switch in the dashboard). Routing stays the same, but instead of
fixed steps Claude chooses its own tools: look up the order (14 synthetic orders), search the help articles,
escalate to a human, and submit a cited reply. It runs on Claude Haiku 5.5, which picked the right tools on all
7 test tickets for about $1 per 1,000 tickets. Claude Opus 5.5 is one setting away: about $31 per 1,000, and more
careful about escalating. Every step is logged, the tools are read-only, and nothing is sent to a customer.

## Results

Tested on 200 clean tickets from the dataset and 44 hand-written messy ones (typos, slang, two issues in one):

| Approach | Clean | Messy | Cost per 1,000 tickets | Median time per ticket |
|---|---|---|---|---|
| ML model (TF-IDF + logistic regression) | 99.5% | 56.8% | $0 | 0.001 s |
| Claude Haiku 5.5 | 99.0% | 93.2% | $0.07 | 1.0 s |
| Local LLM: Qwen3 8B on an RTX 3070 (Ollama) | 94.0% | 86.4% | $0 | 0.18 s |
| Claude Opus 5.5 | 99.0% | 97.7% | $2.92 | 1.2 s |
| **Pipeline: ML, then Haiku when unsure** | **100%** | **95.5%** | **$0.003 - $0.05** | |

**Takeaways**
- On clean, template-like tickets the free ML model is as good as any LLM.
- On realistic messy tickets it collapses, and LLMs hold up because they understand meaning, not just words.
- Combining them beats either alone: the ML model handles easy tickets for free, the LLM handles the rest.
- Haiku gets most of Opus's accuracy at about 1/40 of the price.

**Estimated impact:** about **238 agent hours per week** for a team handling 10,000 tickets, under stated
assumptions (1.5 minutes of manual triage per ticket, 95% routed correctly). See the
[business case](docs/BUSINESS_CASE.md) for the assumptions and a sensitivity table.

**Caveats:** the dataset is synthetic and cleaner than real tickets, and the messy set is small (one ticket = 2.3
points). A real rollout would start with a shadow-mode test on the team's own tickets.

![Model performance](docs/img/dashboard_performance.jpg)

## Run it

**With Docker** (builds the database and trains the model inside the image):

```bash
cp .env.example .env          # add your ANTHROPIC_API_KEY (optional: without it, only the ML model is used)
docker compose up --build
```

- Dashboard: http://localhost:8501
- API docs (try `POST /tickets` in the browser): http://localhost:8000/docs

**Without Docker** (Python 3.11+):

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/ingest.py           # download the dataset into SQLite
python src/classifier.py       # train and evaluate the ML model
streamlit run dashboard/app.py # or: uvicorn src.api:app
```

Optional: `python src/analysis.py` (charts), `python src/rag.py` (retrieval check + sample replies),
`python src/llm_classifier.py` (re-run the model comparison; costs about $0.75 in API credit),
`python src/pipeline.py` (score the cascade on the test sets),
`python src/agent.py [haiku|opus]` (run the agent on 7 test tickets; about $0.01 with Haiku, $0.20 with Opus).

**Tests and lint:** `pytest` and `ruff check .` (also run by GitHub Actions on every push; no API key needed).

**Low-code version (n8n):** the same flow as a visual workflow that calls the API and branches by team.

```bash
npm install -g n8n                                   # needs Node.js 20+
n8n import:workflow --input=n8n/ticket_triage_workflow.json
n8n publish:workflow --id=triageWorkflow01
n8n start                                            # editor: http://localhost:5678
```

With the API running on port 8000, send a ticket to the workflow:

```bash
curl -X POST http://localhost:5678/webhook/new-ticket -H "Content-Type: application/json" \
     -d '{"message": "i forgot my password and cant log in"}'
```

## Project structure

| Path | What it does |
|---|---|
| `src/ingest.py` | Downloads the Bitext dataset into a SQLite `tickets` table |
| `src/analysis.py` | SQL analysis and charts (`docs/img/`) |
| `src/classifier.py` | Trains and evaluates the ML model; `predict(text)` |
| `src/rag.py` | Embeddings, retrieval and cited reply drafts |
| `src/llm_classifier.py` | Classification with Claude Opus, Haiku and a local model; the comparison |
| `src/pipeline.py` | Classify -> route -> draft -> store |
| `src/agent.py` | AI agent: Claude picks the tools (order lookup, help search, escalation) |
| `src/api.py` | FastAPI app |
| `dashboard/app.py` | Streamlit dashboard |
| `n8n/` | The same workflow in n8n (low-code), calling the API |
| `data/kb/` | 22 synthetic help articles |
| `docs/` | Business case, interview notes, results |

## Data

[Bitext customer support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset):
26,872 synthetic customer messages, 11 categories, 27 intents. The help articles and messy test tickets were
written for this project, and so are the 14 orders in `data/orders.csv`. No real customer data is used.

## Stack

Python, pandas, scikit-learn, SQLite, sentence-transformers, Anthropic Claude API, Ollama, FastAPI, Streamlit,
Docker, GitHub Actions, n8n.
