import re
import time
import logging
import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

from state import AgentState, UserProfile
from graph import graph
from database import save_history, get_history

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

load_dotenv()

st.set_page_config(page_title="TechTrend Support", page_icon="🛠️", layout="wide")

# --- Session state init ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"thread_{int(time.time())}"
if "all_threads" not in st.session_state:
    st.session_state.all_threads = [st.session_state.thread_id]
if "pending_escalation" not in st.session_state:
    st.session_state.pending_escalation = False
if "proposed_resolution" not in st.session_state:
    st.session_state.proposed_resolution = ""
if "escalation_username" not in st.session_state:
    st.session_state.escalation_username = ""

# --- Sidebar ---
with st.sidebar:
    st.title("TechTrend Support")
    st.divider()

    # User identity
    username = st.text_input("Your Name", placeholder="e.g. Alice")
    user_id = st.text_input("User ID", placeholder="e.g. user_123")
    st.caption("Enter your details so the assistant knows who you are.")
    st.divider()

    # Session selector
    st.markdown("**Sessions**")
    selected_thread = st.selectbox(
        "Active session",
        options=st.session_state.all_threads,
        index=st.session_state.all_threads.index(st.session_state.thread_id),
        format_func=lambda t: f"{'▶ ' if t == st.session_state.thread_id else ''}{t}",
        label_visibility="collapsed",
    )
    if selected_thread != st.session_state.thread_id:
        st.session_state.thread_id = selected_thread
        st.session_state.messages = []
        st.session_state.pending_escalation = False
        st.session_state.proposed_resolution = ""
        st.rerun()

    if st.button("＋ New Session", use_container_width=True):
        new_thread = f"thread_{int(time.time())}"
        st.session_state.all_threads.append(new_thread)
        st.session_state.messages = []
        st.session_state.thread_id = new_thread
        st.session_state.pending_escalation = False
        st.session_state.proposed_resolution = ""
        st.rerun()

    st.divider()

    # Long-term history expander
    with st.expander("Past Support History", expanded=False):
        if user_id.strip():
            history = get_history(user_id.strip(), limit=10)
            if history:
                for record in history:
                    st.markdown(f"**Q:** {record['query']}")
                    st.caption(f"**A:** {record['resolution'][:120]}{'...' if len(record['resolution']) > 120 else ''}")
                    st.caption(f"_{record['timestamp'][:10]}_")
                    st.divider()
            else:
                st.caption("No past history found for this user.")
        else:
            st.caption("Enter your User ID above to see history.")

# --- Main Chat Area ---
st.title("Customer Support Agent")
st.caption("Powered by LangGraph + OpenAI — ask anything about TechTrend software.")

# Welcome message when chat is empty
if not st.session_state.messages:
    greeting = f"Hello{', ' + username if username else ''}! I'm TechTrend's support assistant. How can I help you today?"
    st.chat_message("assistant").write(greeting)

# Render conversation history
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# --- HITL Escalation Banner ---
if st.session_state.pending_escalation:
    st.warning("This query has been escalated for human review.", icon="⚠️")
    with st.container(border=True):
        st.markdown("**Human Agent Review Required**")
        st.caption(f"Customer: {st.session_state.escalation_username}")
        st.markdown("**AI proposed resolution:**")
        st.info(st.session_state.proposed_resolution)

        edited_resolution = st.text_area(
            "Override resolution (optional — leave as-is to approve):",
            value=st.session_state.proposed_resolution,
            height=100,
            key="hitl_text_area",
        )

        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Approve & Send", use_container_width=True, type="primary"):
                config = {"configurable": {"thread_id": st.session_state.thread_id}}
                logger.info("HITL | approved | thread=%s", st.session_state.thread_id)
                result = graph.invoke(
                    Command(resume={"approved": True, "resolution": edited_resolution}),
                    config=config,
                )
                final_reply = result["messages"][-1].content
                save_history(
                    user_id=user_id.strip() or "anon",
                    query=st.session_state.messages[-1]["content"] if st.session_state.messages else "",
                    resolution=final_reply,
                )
                st.session_state.messages.append({"role": "assistant", "content": final_reply})
                st.session_state.pending_escalation = False
                st.session_state.proposed_resolution = ""
                st.rerun()
        with col2:
            if st.button("❌ Reject", use_container_width=True):
                config = {"configurable": {"thread_id": st.session_state.thread_id}}
                rejection_msg = "I'm sorry, I wasn't able to resolve this automatically. A senior support agent will contact you shortly."
                logger.info("HITL | rejected | thread=%s", st.session_state.thread_id)
                graph.invoke(
                    Command(resume={"approved": False, "resolution": rejection_msg}),
                    config=config,
                )
                save_history(
                    user_id=user_id.strip() or "anon",
                    query=st.session_state.messages[-1]["content"] if st.session_state.messages else "",
                    resolution=rejection_msg,
                )
                st.session_state.messages.append({"role": "assistant", "content": rejection_msg})
                st.session_state.pending_escalation = False
                st.session_state.proposed_resolution = ""
                st.rerun()

# --- Chat Input (disabled during pending escalation) ---
if not st.session_state.pending_escalation:
    if prompt := st.chat_input("Type your message here..."):
        if not username.strip():
            st.warning("Please enter your name in the sidebar before chatting.")
            st.stop()

        st.chat_message("user").write(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        profile = UserProfile(
            user_id=user_id.strip() or "anon",
            username=username.strip(),
        )
        agent_state = AgentState(
            user_id=user_id.strip() or "anon",
            thread_id=st.session_state.thread_id,
            profile=profile,
            messages=[{"role": "user", "content": prompt}],
        )
        config = {"configurable": {"thread_id": st.session_state.thread_id}}

        logger.info(
            "Streaming graph | user=%s | thread=%s | turn=%d",
            username, st.session_state.thread_id, len(st.session_state.messages),
        )

        with st.chat_message("assistant"):
            with st.status("Calling OpenAI via LangGraph...", expanded=True) as status:
                st.write(f"Model: `gpt-4o-mini` | Thread: `{st.session_state.thread_id}`")
                t0 = time.time()

                faq_result: str | None = None      # raw text from search_faq tool
                llm_reply: str | None = None        # LLM-generated response

                for chunk in graph.stream(agent_state, config=config, stream_mode="updates"):
                    for node_name, update in chunk.items():
                        msgs = update.get("messages", [])

                        if node_name == "tool_node":
                            for msg in msgs:
                                tool_name = getattr(msg, "name", "tool")
                                content = str(msg.content)
                                logger.info("stream | tool_result | name=%s | content=%r", tool_name, content[:200])
                                st.write(f"**Tool called:** `{tool_name}`")
                                with st.expander(f"Result from `{tool_name}`", expanded=False):
                                    st.text(content[:1000])
                                if tool_name == "search_faq":
                                    faq_result = content

                        elif node_name == "llm_node" and msgs:
                            last_msg = msgs[-1]
                            if hasattr(last_msg, "content") and last_msg.content:
                                llm_reply = last_msg.content

                elapsed = time.time() - t0

                # Check if graph paused at escalate_node
                graph_state = graph.get_state(config)
                if graph_state.next:
                    interrupts = graph_state.tasks[0].interrupts if graph_state.tasks else []
                    proposed = interrupts[0].value.get("proposed_resolution", "") if interrupts else ""
                    st.session_state.pending_escalation = True
                    st.session_state.proposed_resolution = proposed
                    st.session_state.escalation_username = username
                    logger.info("Graph paused at escalate_node | proposed=%r", proposed[:80])
                    status.update(label=f"Escalated for human review — {elapsed:.2f}s", state="complete")
                    st.rerun()
                else:
                    # Pick response: prefer FAQ content retrieved from DB; fall back to LLM reply
                    if faq_result:
                        # Extract just the top FAQ answer (strip the header and numbering)
                        match = re.search(r"\[1\].*?A:\s*(.+?)(?=\n\n\[2\]|\Z)", faq_result, re.DOTALL)
                        reply = match.group(1).strip() if match else faq_result
                        logger.info("Response source: search_faq (ChromaDB) | length=%d chars", len(reply))
                    else:
                        reply = llm_reply or ""
                        logger.info("Response source: llm_node | length=%d chars", len(reply))

                    logger.info("Graph completed | elapsed=%.2fs | reply_length=%d chars", elapsed, len(reply))
                    save_history(user_id=user_id.strip() or "anon", query=prompt, resolution=reply)
                    status.update(label=f"Done — {elapsed:.2f}s", state="complete")
                    st.write(reply)
                    st.session_state.messages.append({"role": "assistant", "content": reply})
else:
    st.chat_input("Resolve the escalation above before continuing...", disabled=True)
