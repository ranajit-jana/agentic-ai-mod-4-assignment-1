# TechTrend Customer Support Agent

An AI-powered customer support chatbot for TechTrend Innovations, built with **LangGraph**, **OpenAI**, and **Streamlit**. The agent answers product questions from a FAQ knowledge base, remembers past interactions, and escalates sensitive queries to a human agent for review.

---

## How it works — end-to-end flow

```
User types a message
        │
        ▼
   Streamlit (app.py)
   builds AgentState
        │
        ▼
   LangGraph graph
   ┌────────────────────────────────────────────────────────────┐
   │                                                            │
   │  START ──► llm_node ──► tool_node ──► llm_node (loop)     │
   │                │                                           │
   │                ├── escalation keywords? ──► escalate_node  │
   │                │         (graph PAUSES for human review)   │
   │                └── no tool calls, no escalation ──► END    │
   │                                                            │
   └────────────────────────────────────────────────────────────┘
        │
        ▼
   Response shown in chat
   Interaction saved to SQLite
```

### Step-by-step

1. **User submits a message** in the Streamlit UI.
2. `app.py` wraps it into an `AgentState` (with user identity and session thread ID) and calls `graph.stream()`.
3. The graph always starts at **`llm_node`**, which trims the conversation to the last 5 messages and sends it to `gpt-4o-mini`. The system prompt instructs the LLM to call `search_faq` before answering any product question.
4. **Routing after `llm_node`**:
   - If the LLM issued a tool call → graph goes to **`tool_node`** → executes the tool → returns to `llm_node` to compose the final answer.
   - If the user's message contains an escalation keyword (e.g. *refund*, *fraud*, *cancel account*, *manager*) → graph goes to **`escalate_node`**.
   - Otherwise → graph ends and the reply is shown.
5. **`escalate_node`** calls `interrupt()`, which **pauses** the graph and surfaces a review panel in Streamlit. The human agent can approve the AI's proposed answer, edit it, or reject it entirely. On approval, the graph resumes and sends the final answer.
6. Every completed interaction is saved to **SQLite** via `database.py` so the user's history is available in future sessions.

---

## File reference

| File | What it does |
|---|---|
| `state.py` | Defines the data shapes for the whole system |
| `database.py` | SQLite layer for persisting support history |
| `vector_store.py` | Builds and queries the ChromaDB FAQ index |
| `tools.py` | Exposes two callable tools to the LLM |
| `graph.py` | Assembles and compiles the LangGraph state machine |
| `app.py` | Streamlit UI — chat window, sidebar, HITL panel |
| `faq.txt` | Raw FAQ knowledge base (19 Q&A pairs) |
| `details.txt` | Assignment problem statement |
| `.env` | API key (not committed — see `.env_rename` for template) |

### `state.py` — data schemas

Three Pydantic models validated at construction time:

- **`UserProfile`** — `user_id`, `username`, `email`. Both `user_id` and `username` must be non-empty strings.
- **`QueryHistory`** — `query`, `resolution`, `timestamp`. Auto-stamps the timestamp if omitted.
- **`AgentState`** — the single object passed through the entire graph. Fields:
  - `messages` — current session messages; uses LangGraph's `add_messages` reducer (appends, never overwrites).
  - `user_id`, `thread_id` — session identity.
  - `user_history` — list of `QueryHistory` entries loaded from SQLite (long-term memory).
  - `profile` — optional `UserProfile`.
  - `escalated`, `proposed_resolution` — HITL state flags.

### `database.py` — SQLite persistence

Creates `support.db` in the project root with a single table `user_history`. Three functions:

- `init_db()` — creates the table and index on first import (called automatically).
- `save_history(user_id, query, resolution)` — inserts one row after each completed interaction.
- `get_history(user_id, limit)` — returns the most recent rows for a user (used in the sidebar and injected into the system prompt).

### `vector_store.py` — FAQ knowledge base

Reads `faq.txt`, splits it into one `Document` per Q&A block, embeds each chunk with `text-embedding-3-small`, and persists the vectors to `./chroma_db/` using ChromaDB. The store is lazy: it only re-embeds if the collection is empty (or `force=True`).

- `populate_vector_store()` — call once to build the index. Run `python vector_store.py` directly to rebuild it.
- `get_vector_store()` — returns the live Chroma collection for similarity search.

### `tools.py` — LLM-callable tools

Two tools registered in `ALL_TOOLS` and bound to the LLM:

- **`fetch_user_history(user_id)`** — queries SQLite for the user's past interactions. The LLM calls this when the user references a previous issue.
- **`search_faq(query)`** — runs a similarity search over ChromaDB and returns the top-3 matching FAQ entries. The system prompt instructs the LLM to always call this before answering product questions.

### `graph.py` — LangGraph state machine

Builds a `StateGraph(AgentState)` with three nodes:

| Node | Role |
|---|---|
| `llm_node` | Trims messages, builds system prompt, calls the LCEL chain (`prompt | llm_with_tools`). Returns the LLM response (possibly with tool calls). |
| `tool_node` (logged) | Executes any tool calls made by the LLM and appends the results as `ToolMessage`s. Wraps LangGraph's built-in `ToolNode` with extra logging. |
| `escalate_node` | Pauses the graph via `interrupt()` and waits for a human decision. Resumes when `Command(resume=...)` is sent from the UI. |

Edge logic in `route_after_llm`:
1. Tool calls present → `tool_node`
2. Escalation keyword in last human message → `escalate_node`
3. Otherwise → `END`

The graph uses `SqliteSaver` (backed by the same `support.db`) as its checkpointer, giving it **short-term memory** across turns within a session thread.

### `app.py` — Streamlit UI

- **Sidebar** — name/user-ID inputs, session selector, "New Session" button, past support history expander.
- **Main chat area** — renders conversation history, streams graph output (tool calls are shown in expandable panels), and displays the final reply.
- **HITL escalation banner** — appears when the graph pauses at `escalate_node`. Shows the AI's proposed resolution with an editable text area plus Approve / Reject buttons. On approval, sends `Command(resume=...)` to resume the graph.

---

## Setup

### Prerequisites
- Python 3.11+
- An OpenAI API key

### Install

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Configure

```bash
cp .env_rename .env
# Edit .env and set your OpenAI key:
# OPENAI_API_KEY=sk-proj-...
```

### Build the FAQ vector index (first run only)

```bash
python vector_store.py
```

This embeds all 19 FAQ entries and persists them to `./chroma_db/`. You only need to run this once (or when `faq.txt` changes).

### Run

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Key design decisions

| Decision | Reason |
|---|---|
| LangGraph `StateGraph` | Gives explicit, inspectable control flow — easy to add nodes or change routing |
| `interrupt()` for HITL | Pauses the graph mid-execution without losing state; graph resumes exactly where it left off |
| `SqliteSaver` checkpointer | Persists short-term session context across page refreshes without an external service |
| ChromaDB for FAQ | Semantic search surfaces the right answer even when the user's phrasing differs from the FAQ |
| Separate SQLite history table | Long-term memory decoupled from graph checkpoints; queryable by `user_id` across all sessions |
| Message trimming to 5 | Keeps the context window small and costs low while preserving the most recent turns |
