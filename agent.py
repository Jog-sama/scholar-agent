import json
import os
from openai import OpenAI
from dotenv import load_dotenv
from tools import TOOL_FUNCTIONS, TOOL_SCHEMAS

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM_PROMPT = """You are ScholarAgent, a research synthesis assistant.

Given a research question, search across multiple sources before writing anything. Follow this order:

1. Use arxiv_search to find recent papers. Try 2 or 3 different query phrasings.
2. Use semantic_scholar_search to find foundational, highly-cited papers.
3. Use web_search for practical context like blog posts, benchmark leaderboards, GitHub repos, or survey articles.

Do not synthesize until you have called all three tools at least once. If early results are thin, reformulate the query and try again.

Write your final response in this structure:

## Overview
2-3 sentences on the problem and why it matters.

## Foundational Papers
Key papers that shaped the field. Include authors, year, citation count where available, and a one-sentence summary of the contribution.

## Recent Work
Papers roughly from 2022 onward. Include ArXiv IDs where available.

## Trends and Open Problems
Where the field is heading and what remains unsolved.

## Where to Start
2-3 recommended entry points for someone new to this area."""


def run_agent(query: str, max_iterations: int = 10):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query}
    ]
    trace = []

    for i in range(max_iterations):
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto"
        )

        msg = response.choices[0].message
        messages.append(msg)

        if msg.tool_calls is None:
            return msg.content, trace

        for tool_call in msg.tool_calls:
            name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)
            trace.append(f"iter {i+1}  {name}  args={json.dumps(args)}")

            fn = TOOL_FUNCTIONS.get(name)
            result = fn(**args) if fn else json.dumps({"error": "unknown tool"})
            trace.append(f"         returned {len(result)} chars")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })

    return "Hit iteration limit before finishing.", trace
