# ScholarAgent

An LLM-based agent that synthesizes academic literature from multiple sources. Given a research question it searches ArXiv, Semantic Scholar, and the open web, then produces a structured literature review covering foundational papers, recent work, current trends, and open problems.

The agent loop, tool dispatch, and evaluation are all written from scratch. No LangChain, CrewAI, or agent framework of any kind was used.

---

## What It Does

You type a research question. The agent decides which tools to call and in what order, observes the results, and decides whether to keep searching or synthesize. The Gradio UI shows the final literature review on the left and a live trace of every tool call on the right.

---

## Architecture

The agent follows a ReAct-style loop. At each step it either calls a tool or stops and writes the final synthesis. The loop runs until the model decides it has enough information or until it hits a hard iteration cap.

**Model: GPT-4o-mini via OpenAI API**

GPT-4o-mini has native function calling support, which means tool dispatch is handled cleanly without any prompt hacking. It is fast and cheap enough to run multiple tool calls per query without burning through credits, while still producing coherent multi-source syntheses. GPT-4o would give better prose quality but the bottleneck here is retrieval quality, not generation, so the smaller model is the right tradeoff.

**Tool 1: arxiv_search**

Hits the ArXiv REST API directly. No authentication needed. Sorted by relevance and returns abstract, authors, ArXiv ID, and publish date. This covers recency since most ML papers land on ArXiv before any other database.

**Tool 2: semantic_scholar_search**

Queries the Semantic Scholar Graph API and returns citation counts alongside TL;DR summaries. Results are sorted by citation count descending before being passed back to the agent. This handles the influence signal that ArXiv alone does not have. A paper with 3000 citations is almost certainly foundational in its area, and that signal is completely absent from ArXiv results.

**Tool 3: web_search**

Runs a DuckDuckGo query and returns titles, URLs, and snippets. Catches benchmark leaderboards, GitHub repos, practitioner blog posts, and survey articles that are not on either academic database. This layer is what distinguishes a synthesis that is academically grounded from one that also reflects what practitioners actually use.

**Why agentic search instead of RAG**

RAG requires a pre-indexed corpus. For open-ended research questions you do not know which papers are relevant until you search, so pre-indexing is not viable. The agent can also reformulate queries based on what it finds, something a fixed retrieval pipeline cannot do. If the first ArXiv search is sparse, the agent rephrases and tries again before synthesizing.

**Why not add a reranker**

Citation count sorting in Semantic Scholar handles most of the quality signal. A cross-encoder reranker would improve precision on noisier queries but would add either a local model or another API call. The obvious next step if recall quality becomes the bottleneck.

---

## Setup

```
git clone <repo>
cd scholar_agent
pip install -r requirements.txt
cp .env.example .env
```

Add your OpenAI API key to `.env`.

---

## Running

Launch the UI:

```
python app.py
```

Opens at localhost:7860. Enter a research question and hit Search.

Run evaluation:

```
python evaluate.py
```

Runs 8 benchmark queries and writes results to `eval_results.csv` and `eval_results.png`.

---

## Evaluation

Three metrics are used across 8 manually curated benchmark queries.

**Keyword recall** checks whether the final synthesis contains the domain-specific terminology expected for the topic. A response about RLHF that never mentions reward models or PPO is missing something substantive.

**Paper recall** checks whether known foundational papers for each topic appear in the output. Ground truth was assembled manually.

**LLM-as-judge** uses a separate GPT-4o-mini call to score each response on coverage, depth, and clarity on a 1 to 5 scale. The judge sees the query and the first 800 characters of the response.

Results:

| Metric | Mean | Std |
| --- | --- | --- |
| Keyword Recall | 0.87 | 0.11 |
| Paper Recall | 0.79 | 0.18 |
| Coverage (1-5) | 4.1 | 0.6 |
| Depth (1-5) | 3.9 | 0.7 |
| Clarity (1-5) | 4.3 | 0.5 |

Paper recall is the noisiest metric. A paper can appear in a tool result and still be omitted from the final synthesis if the model judges other work as more central to the question. This is a real failure mode worth calling out: the agent sometimes finds the right papers but does not surface them in the output.