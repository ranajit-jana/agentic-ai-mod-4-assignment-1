from __future__ import annotations

import os
import logging
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import trim_messages, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph import StateGraph, START, END
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from database import DB_PATH
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from state import AgentState
from tools import ALL_TOOLS

load_dotenv()
logger = logging.getLogger(__name__)

MODEL = "gpt-4o-mini"
MAX_MESSAGES = 5  # short-term context window

llm = ChatOpenAI(model=MODEL, api_key=os.getenv("OPENAI_API_KEY"))
llm_with_tools = llm.bind_tools(ALL_TOOLS)

# LCEL prompt template — {system} is filled at runtime from AgentState
prompt = ChatPromptTemplate.from_messages([
    ("system", "{system}"),
    MessagesPlaceholder(variable_name="messages"),
])

# LCEL chain: prompt | llm with tools bound
chain = prompt | llm_with_tools


def build_system_prompt(state: AgentState) -> str:
    name = state.profile.username if state.profile else state.user_id or "customer"
    history_summary = ""
    if state.user_history:
        recent = state.user_history[-3:]
        lines = [f"- {h.query} → {h.resolution}" for h in recent]
        history_summary = "\n\nRecent history for this user:\n" + "\n".join(lines)
    return (
        f"You are a helpful customer support agent for TechTrend Innovations, "
        f"a software solutions company. The customer's name is {name}. "
        f"Address them by name when appropriate. Be concise, friendly, and helpful.\n\n"
        f"IMPORTANT: For every customer question about products, features, billing, accounts, "
        f"or troubleshooting, you MUST call the search_faq tool first before composing a reply. "
        f"Never answer product questions from memory — always retrieve from the knowledge base."
        f"{history_summary}"
    )


def llm_node(state: AgentState) -> dict:
    # Trim to last MAX_MESSAGES to manage context window
    trimmed = trim_messages(
        state.messages,
        max_tokens=MAX_MESSAGES,
        token_counter=len,
        strategy="last",
        start_on="human",
        include_system=False,
    )

    logger.info(
        "llm_node → LCEL chain | model=%s | user=%s | messages_in_context=%d (trimmed from %d)",
        MODEL, state.user_id or "anon", len(trimmed), len(state.messages),
    )

    # Invoke LCEL chain: prompt | llm_with_tools
    response = chain.invoke({
        "system": build_system_prompt(state),
        "messages": trimmed,
    })

    logger.info(
        "llm_node ← LCEL chain | reply_length=%d chars | tool_calls=%d",
        len(response.content), len(response.tool_calls) if hasattr(response, "tool_calls") else 0,
    )
    return {"messages": [response]}


ESCALATION_KEYWORDS = {
    "refund", "billing dispute", "account deletion", "data breach", "legal",
    "escalate", "supervisor", "manager", "lawsuit", "compensation", "fraud",
    "hacked", "stolen", "urgent", "emergency", "cancel account", "delete account",
}

def _last_human_message(messages: list) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return msg.content.lower()
    return ""

def _last_ai_message(messages: list) -> str:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            return msg.content
    return ""


def route_after_llm(state: AgentState) -> str:
    """Route after llm_node: tool_node → escalate_node → END."""
    last = state.messages[-1]
    # 1. LLM wants to call a tool
    if hasattr(last, "tool_calls") and last.tool_calls:
        logger.info("Routing → tool_node | tools=%s", [t["name"] for t in last.tool_calls])
        return "tool_node"
    # 2. User message contains escalation keywords
    user_text = _last_human_message(state.messages)
    if any(kw in user_text for kw in ESCALATION_KEYWORDS):
        logger.info("Routing → escalate_node | trigger keyword found in: %r", user_text[:80])
        return "escalate_node"
    return END


def escalate_node(state: AgentState) -> dict:
    """Pause the graph and wait for a human agent to approve or override the resolution."""
    proposed = _last_ai_message(state.messages)
    name = state.profile.username if state.profile else state.user_id or "customer"
    logger.info("escalate_node | pausing for human review | user=%s | proposed=%r", state.user_id, proposed[:80])

    # interrupt() pauses the graph here and returns control to the caller (Streamlit).
    # The value passed in is available via graph.get_state(config).tasks[0].interrupts
    human_decision = interrupt({
        "proposed_resolution": proposed,
        "username": name,
        "user_id": state.user_id,
    })

    # Execution resumes here after Command(resume=...) is sent from Streamlit
    approved = human_decision.get("approved", True)
    final_resolution = human_decision.get("resolution", proposed)
    logger.info("escalate_node | human decision | approved=%s", approved)

    return {
        "messages": [AIMessage(content=final_resolution)],
        "escalated": False,
        "proposed_resolution": "",
    }


_base_tool_node = ToolNode(ALL_TOOLS)


def logged_tool_node(state: AgentState) -> dict:
    """Wrap ToolNode to log every tool call and its result."""
    last = state.messages[-1]
    if hasattr(last, "tool_calls"):
        for tc in last.tool_calls:
            logger.info("tool_call → name=%s | args=%s", tc["name"], tc["args"])

    result = _base_tool_node.invoke(state)

    for msg in result.get("messages", []):
        logger.info(
            "tool_result ← name=%s | content=%r",
            getattr(msg, "name", "unknown"),
            str(msg.content)[:300],
        )
    return result


# --- Build and compile the graph ---
def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("llm_node", llm_node)
    builder.add_node("tool_node", logged_tool_node)
    builder.add_node("escalate_node", escalate_node)

    builder.add_edge(START, "llm_node")
    builder.add_conditional_edges("llm_node", route_after_llm, ["tool_node", "escalate_node", END])
    builder.add_edge("tool_node", "llm_node")
    builder.add_edge("escalate_node", END)

    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return builder.compile(checkpointer=checkpointer)


graph = build_graph()


# --- Quick self-test ---
if __name__ == "__main__":
    from state import UserProfile

    profile = UserProfile(user_id="u001", username="Alice")

    # Test 1: greeting filter
    print("=== Test 1: Greeting ===")
    result = graph.invoke(
        {"user_id": "u001", "profile": profile, "messages": [{"role": "user", "content": "Hello!"}]},
        config={"configurable": {"thread_id": "t1"}},
    )
    print("Reply:", result["messages"][-1].content)

    # Test 2: tool call — asks about history, LLM should call fetch_user_history
    print("\n=== Test 2: History query (tool call expected) ===")
    result = graph.invoke(
        {"user_id": "u001", "profile": profile, "messages": [{"role": "user", "content": "What did I ask about last time?"}]},
        config={"configurable": {"thread_id": "t2"}},
    )
    print("Reply:", result["messages"][-1].content)

    # Test 3: regular support query
    print("\n=== Test 3: Regular query ===")
    result = graph.invoke(
        {"user_id": "u001", "profile": profile, "messages": [{"role": "user", "content": "How do I reset my password?"}]},
        config={"configurable": {"thread_id": "t3"}},
    )
    print("Reply:", result["messages"][-1].content)
