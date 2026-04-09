import json
import time
import os
import pandas as pd
import matplotlib.pyplot as plt
from openai import OpenAI
from dotenv import load_dotenv
from agent import run_agent

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

BENCHMARK = [
    {
        "query": "attention mechanism self-attention transformers NLP",
        "required_keywords": ["attention", "transformer", "self-attention"],
        "known_papers": ["Attention Is All You Need", "BERT", "GPT"],
    },
    {
        "query": "RLHF reinforcement learning from human feedback language models",
        "required_keywords": ["RLHF", "reward model", "PPO"],
        "known_papers": ["InstructGPT", "Constitutional AI", "reward"],
    },
    {
        "query": "diffusion models image generation score matching DDPM",
        "required_keywords": ["diffusion", "DDPM", "score"],
        "known_papers": ["DDPM", "score-based", "Stable Diffusion"],
    },
    {
        "query": "parameter efficient fine-tuning LoRA low rank adaptation",
        "required_keywords": ["LoRA", "adapter", "fine-tuning"],
        "known_papers": ["LoRA", "prefix tuning", "adapter"],
    },
    {
        "query": "LLM hallucination detection and mitigation factuality",
        "required_keywords": ["hallucination", "faithfulness", "factuality"],
        "known_papers": ["TruthfulQA", "RAG", "factual"],
    },
    {
        "query": "multi-agent LLM systems tool use reasoning planning",
        "required_keywords": ["agent", "tool", "planning"],
        "known_papers": ["ReAct", "Toolformer", "AutoGPT"],
    },
    {
        "query": "vision language models visual question answering CLIP",
        "required_keywords": ["vision", "multimodal", "CLIP"],
        "known_papers": ["CLIP", "LLaVA", "Flamingo"],
    },
    {
        "query": "graph neural networks node classification link prediction",
        "required_keywords": ["GNN", "graph", "node"],
        "known_papers": ["GCN", "GAT", "GraphSAGE"],
    },
]


def llm_judge(query: str, response: str) -> dict:
    prompt = (
        f"Rate this research synthesis on a scale of 1 to 5 for each dimension.\n\n"
        f"Query: {query}\n\n"
        f"Response (truncated): {response[:800]}\n\n"
        f"Reply with only valid JSON, no other text: "
        f'{{\"coverage\": N, \"depth\": N, \"clarity\": N}}'
    )
    result = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=100
    )
    try:
        return json.loads(result.choices[0].message.content.strip())
    except Exception:
        return {"coverage": 3, "depth": 3, "clarity": 3}


def score(response: str, item: dict) -> dict:
    lower = response.lower()
    kw_recall = sum(1 for k in item["required_keywords"] if k.lower() in lower) / len(item["required_keywords"])
    paper_recall = sum(1 for p in item["known_papers"] if p.lower() in lower) / len(item["known_papers"])
    judge_scores = llm_judge(item["query"], response)
    return {
        "query": item["query"][:45],
        "kw_recall": round(kw_recall, 2),
        "paper_recall": round(paper_recall, 2),
        **judge_scores
    }


def run_evaluation():
    results = []
    for i, item in enumerate(BENCHMARK):
        print(f"[{i+1}/{len(BENCHMARK)}] {item['query'][:55]}")
        try:
            response, _ = run_agent(item["query"])
            metrics = score(response, item)
            results.append(metrics)
            print(f"  kw_recall={metrics['kw_recall']}  paper_recall={metrics['paper_recall']}  coverage={metrics.get('coverage')}")
        except Exception as e:
            print(f"  failed: {e}")
        time.sleep(2)
    return results


def plot_results(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    x = list(range(len(df)))
    w = 0.35
    axes[0].bar([i - w/2 for i in x], df["kw_recall"], w, label="Keyword Recall", color="#4C8BF5")
    axes[0].bar([i + w/2 for i in x], df["paper_recall"], w, label="Paper Recall", color="#34A853")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([q + "..." for q in df["query"]], rotation=45, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.15)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Retrieval Performance per Query")
    axes[0].legend()
    axes[0].axhline(df["kw_recall"].mean(), color="#4C8BF5", linestyle="--", alpha=0.4)
    axes[0].axhline(df["paper_recall"].mean(), color="#34A853", linestyle="--", alpha=0.4)

    cats = ["coverage", "depth", "clarity"]
    means = [df[c].mean() for c in cats]
    bars = axes[1].bar(cats, means, color=["#EA4335", "#FBBC04", "#34A853"])
    axes[1].set_ylim(0, 5.5)
    axes[1].set_ylabel("Score (1 to 5)")
    axes[1].set_title("LLM Judge Quality Scores")
    for bar, val in zip(bars, means):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.1, f"{val:.2f}", ha="center", fontweight="bold")

    plt.suptitle("ScholarAgent Evaluation Results", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("eval_results.png", dpi=150, bbox_inches="tight")
    print("Saved eval_results.png")
    plt.show()


if __name__ == "__main__":
    results = run_evaluation()
    df = pd.DataFrame(results)

    print("\nFull Results")
    print(df.to_string(index=False))
    print("\nAggregates")
    for col in ["kw_recall", "paper_recall", "coverage", "depth", "clarity"]:
        print(f"  {col}: {df[col].mean():.2f} (std {df[col].std():.2f})")

    df.to_csv("eval_results.csv", index=False)
    plot_results(df)
