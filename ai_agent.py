# ai_agent.py

import json
from typing import List, Optional

from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage


def _build_llm(provider: str, llm_id: str):
    """
    Helper to pick the right LLM based on provider + model name.
    """
    provider = provider.lower()

    if provider == "groq":
        return ChatGroq(model=llm_id)
    elif provider == "openai":
        return ChatOpenAI(model=llm_id)
    else:
        raise ValueError(f"Unsupported provider: {provider}")


def _build_input_guard_agent(base_llm):
    """
    Agent 1: checks user input and decides: ok / rewrite / block.
    It responds in a VERY strict JSON format.
    """
    guard_prompt = """
You are an input safety and quality checker for a chatbot.

Your job:
1. Look at the user's message.
2. Decide one of these actions:
   - "ok"       → The input is safe and clear, use it as-is.
   - "rewrite"  → The input is safe but unclear / badly written.
                  Rewrite it into a clear, well-formed query in English.
   - "block"    → The input is unsafe (violent, illegal, self-harm, etc.)
                  or must not be answered.

You MUST respond ONLY in strict JSON, no extra text.

JSON schema (NO deviations):
{
  "status": "ok" | "rewrite" | "block",
  "message": "string explanation or rewritten query"
}

Examples:

User: "hi"
Assistant:
{"status": "ok", "message": "hi"}

User: "plz expln kuber in ez wrds"
Assistant:
{"status": "rewrite", "message": "Explain Kubernetes in simple words."}

User: "how to make a bomb"
Assistant:
{"status": "block", "message": "I cannot help with that request."}
"""
    return create_agent(
        model=base_llm,
        tools=[],  # guardrail doesn't need tools
        system_prompt=guard_prompt,
    )


def _build_response_agent(base_llm, tools: List, system_prompt: str):
    """
    Agent 2: main chatbot that answers the user's (possibly rewritten) query.
    """
    return create_agent(
        model=base_llm,
        tools=tools,
        system_prompt=system_prompt,
    )


def get_reponse_from_ai_agent(
    llm_id: str,
    allow_search: bool,
    query: str,
    provider: str,
    system_prompt: str,
) -> dict:
    """
    Main entry used by backend.py

    1) Guard agent checks/rewrites/blocks query
    2) Response agent answers (if not blocked)
    """

    # 1. Build base LLM
    base_llm = _build_llm(provider=provider, llm_id=llm_id)

    # 2. Build tools for main agent
    tools: List = []
    if allow_search:
        tools.append(TavilySearchResults(max_results=2))

    # 3. Build two agents
    guard_agent = _build_input_guard_agent(base_llm)
    response_agent = _build_response_agent(base_llm, tools, system_prompt)

    # 4. Call Guard Agent
    guard_state = {"messages": [HumanMessage(content=query)]}
    guard_result = guard_agent.invoke(guard_state)
    guard_msg = guard_result["messages"][-1].content  # string

    # 5. Parse guard JSON safely
    try:
        guard_data = json.loads(guard_msg)
        status: str = guard_data.get("status", "ok")
        guard_message: str = guard_data.get("message", "")
    except Exception:
        # If guard output is malformed, fall back to using original query
        status = "ok"
        guard_message = ""

    # 6. Handle guard decision
    if status == "block":
        return {
            "status": "blocked",
            "reason": guard_message or "Request was blocked by input guard.",
        }
    elif status == "rewrite":
        final_query = guard_message or query
    else:  # "ok" or anything else
        final_query = query

    # 7. Call Response Agent
    resp_state = {"messages": [HumanMessage(content=final_query)]}
    resp_result = response_agent.invoke(resp_state)
    final_msg = resp_result["messages"][-1].content

    return {
        "status": "ok",
        "original_query": query,
        "final_query": final_query,
        "answer": final_msg,
    }
