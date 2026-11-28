# Business Case: AI-Assisted Support Ticket Triage

*Status: complete (Session 4). Accuracy and cost figures are measured; volumes, times and hourly cost are stated
assumptions to replace with a real team's numbers.*

## The problem

Every incoming support ticket has to be **read, categorised and routed** to the right team before anyone can help
the customer. In many support teams this triage is done by hand, and it causes three problems:

1. **It's slow.** An agent spends time reading and routing each ticket before any real work starts, and during
   busy periods tickets wait in a shared queue.
2. **It's inconsistent.** Different agents label the same kind of ticket differently. Misrouted tickets bounce
   between teams, which adds delay and frustrates the customer.
3. **It doesn't scale.** More tickets means more triage hours. That time is spent on sorting, not solving.

On top of routing, agents often write replies from scratch, even though most questions (refunds, invoices,
delivery times) are answered by existing help articles.

## Who is affected

| Who | How |
|---|---|
| **Customers** | Wait longer for a first useful answer; get passed between teams |
| **Support agents** | Spend part of every shift on repetitive sorting and retyping standard answers |
| **Team leads** | Can't easily see what customers are contacting them about, or plan staffing around it |
| **The business** | Pays for triage hours instead of problem-solving, and risks lower customer satisfaction |

## Proposed solution

An assistant that, for each new ticket:

1. **Classifies** it into a category (e.g. REFUND, INVOICE, DELIVERY).
2. **Routes** it to the team that owns that category.
3. **Drafts a reply** grounded in the relevant help articles and says which article it used, so the agent
   reviews and edits instead of writing from scratch.

A human stays in the loop: the agent checks the category and the draft before anything goes to the customer.

## What we will measure

| Question | Metric | When |
|---|---|---|
| How often is the category right? | Accuracy, plus precision, recall and F1 **per category** | Session 2 (ML), Session 3 (LLM) |
| Which categories get confused? | Confusion matrix | Session 2 |
| Do we need an LLM, or does a simple model do the job? | ML vs cloud LLM vs local LLM on accuracy, cost and speed | Session 3 |
| What does it cost to run? | Cost per 1,000 tickets | Session 3 |
| How fast is it? | Seconds per ticket | Session 3 |
| What is it worth? | Estimated agent hours saved per week (formula below) | Session 4 |

**Per-category metrics matter here** because the categories are imbalanced: ACCOUNT is 22% of tickets, CANCEL only
3.5%. A model could ignore small categories completely and still score high overall accuracy.

## What we measured

| Approach | Clean tickets | Messy tickets | Cost per 1,000 tickets |
|---|---|---|---|
| ML model alone | 99.5% | 56.8% | $0 |
| Claude Haiku 5.5 alone | 99.0% | 93.2% | $0.07 |
| Claude Opus 5.5 alone | 99.0% | 97.7% | $2.92 |
| **Pipeline: ML, then Haiku when ML is unsure** | **100%** | **95.5%** | **$0.003 - $0.05** |

The pipeline lets the free ML model answer when it is at least 60% confident and asks Claude Haiku otherwise.
That threshold was chosen from data: on clean tickets the ML model is never wrong above it, and on messy tickets
95% of its mistakes fall below it. Reply drafts (Claude Opus, grounded in the help articles) cost about $0.012 each.

## Impact estimate

```
hours saved per week = tickets per week
                     × triage minutes saved per ticket
                     × share of tickets routed correctly
                     ÷ 60
```

**Assumptions** (illustrative; replace with the team's real numbers):

| Input | Value | Source |
|---|---|---|
| Tickets per week | 10,000 | Assumption: a mid-sized support team |
| Manual triage time per ticket | 1.5 minutes (read, decide, route) | Assumption |
| Share routed correctly | **95%** | Measured: 95.5% on messy tickets, the conservative end |
| Agent cost | 25 EUR per hour | Assumption |

Misrouted tickets still need manual handling, so they count as **zero savings**.

**Result:** 10,000 × 1.5 × 0.95 ÷ 60 = **about 238 agent hours per week**, roughly 6 full-time people's worth of
sorting, or about **5,900 EUR per week** at 25 EUR/hour.

**Running cost:** classification about $0.50 per week. Reply drafts with Opus for every ticket: about $120 per week,
small next to the time saved, but the first thing to optimise (e.g. draft only for categories where agents
actually reuse drafts).

**How sensitive is this?** Hours saved per week:

| Tickets per week \ Minutes per ticket | 0.5 | 1.5 | 3 |
|---|---|---|---|
| 2,000 | 16 | 48 | 95 |
| 10,000 | 79 | 238 | 475 |
| 50,000 | 396 | 1,188 | 2,375 |

Even at the low end, a small team handling 2,000 tickets a week at 30 seconds each saves about 2 working days a week.

**Not counted (upside, not measured):**
- Time saved by starting from a draft reply instead of a blank page. We haven't measured how often agents would
  use the drafts as-is, so it's left out rather than guessed.
- Faster first response for customers, because tickets land in the right queue immediately.

**What these hours mean:** capacity, not headcount cuts. Time moves from sorting tickets to solving problems.

## How I'd validate this with a real team
1. Measure the real triage time per ticket (a week of timestamps, or ask agents).
2. Run the pipeline in **shadow mode** for 2 weeks: it predicts, humans still route, and we compare.
3. Use the shadow results to set the confidence threshold and decide which categories to auto-route first.

## What the data can and can't tell us

We use the public **Bitext customer support dataset**: 26,872 synthetic customer messages labelled with
11 categories and 27 intents. No real customer data is used.

**Findings from the Session 1 analysis** (charts in [`img/`](img/)):

- **Category sizes are uneven, but by design.** Every intent has ~1,000 examples; ACCOUNT is the largest category
  only because it groups 6 intents, while CANCEL and SUBSCRIPTION have 1 each.
- **Messages are short and clean:** median 9 words, maximum 16, each about a single topic.

**Limitation:** real tickets are longer, messier, often cover several issues and have uneven volumes. Results on
this dataset are an **optimistic upper bound**. Before a real rollout, the first step would be to test on a sample
of the team's own historical tickets and interview agents about where triage actually costs them time.
