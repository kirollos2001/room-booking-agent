# Hotel Room Booking — Dynamic Concierge Agent

A minimal, autonomous AI agent that handles **hotel room bookings only**. Built for the APPGAIN.io AI Internship Technical Assessment.

The agent runs a conversational loop using native LLM tool/function calling. It dynamically decides when to ask for missing details, when to query a mock availability tool, and when to seal a strictly validated booking schema. It also includes the bonus **long-term preference store** so returning guests are recognized in subsequent sessions.

---

## 1. Quick Start

```bash
# 1. Clone and enter
git clone <your-fork-url> room-booking-agent
cd room-booking-agent

# 2. Create a virtual env (recommended)
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure your API key
cp .env.example .env
# edit .env and set OPENAI_API_KEY=sk-...

# 5. Run
python main.py
```

You'll see a CLI prompt. Type naturally — the agent figures out what's missing and asks for it.

---

## 2. Project Layout

```
room-booking-agent/
├── README.md              # You are here.
├── requirements.txt       # openai, pydantic, python-dotenv
├── .env.example           # Template for environment variables
├── .gitignore
├── main.py                # Interactive CLI entry point
├── agent.py               # Agentic loop orchestrator (the brain)
├── tools.py               # Mock tool + OpenAI tool schemas
├── schemas.py             # Pydantic validation models
├── preferences.py         # Long-term JSON-backed preference store
├── session_log.txt        # Sample terminal sessions (deliverable §4.3)
└── data/
    └── preferences.json   # Auto-created on first run
```

Clear separation of concerns: orchestration (`agent.py`) is decoupled from tools (`tools.py`) and from validation (`schemas.py`).

---

## 3. How the Agent Works

### 3.1 The agentic loop (assessment §2.1)

`BookingAgent._run_loop` is the main loop. Each iteration:

1. Calls the LLM with the full message history and the registered tool schemas.
2. If the LLM responds with plain text → that's the user-facing reply, loop ends.
3. If the LLM responds with `tool_calls` → each tool is executed, the JSON result is appended to the message history with `role="tool"`, and the loop runs again so the LLM can react.

The LLM autonomously decides which tool to call and when. It is NOT walked through a rigid step-by-step form. Capped at `max_iters=8` to prevent runaway loops.

### 3.2 The mock tool (assessment §2.2)

`check_room_availability(room_type, check_in_date, check_out_date)` returns a deterministic dict from a small in-memory inventory. `Penthouse` is intentionally marked `Fully Booked` so reviewers can verify both branches.

A second tool, `finalize_booking`, is what the LLM calls to seal a reservation once all info is gathered.

### 3.3 Pydantic validation & self-correction (assessment §2.3)

`schemas.BookingSchema` enforces all four mandatory constraints:

| Field             | Constraint                                                  |
|-------------------|-------------------------------------------------------------|
| `guest_name`      | Non-empty AND contains both first and last name.            |
| `room_type`       | Exactly one of `Single, Double, Suite, Penthouse`.          |
| `check_in_date`   | ISO `YYYY-MM-DD`, must be today or future.                  |
| `check_out_date`  | ISO `YYYY-MM-DD`, must be strictly after `check_in_date`.   |

When `finalize_booking` is invoked, the agent constructs a `BookingSchema`. If a `ValidationError` is raised, the agent **does not crash** — it serializes the error list and returns it as the `tool` message:

```json
{
  "status": "validation_error",
  "errors": [
    {"type": "value_error", "loc": ["check_in_date"],
     "msg": "Value error, check_in_date must be ISO format YYYY-MM-DD, got 'next Friday'"}
  ],
  "hint": "Re-read each error, fix the offending argument, and call finalize_booking again."
}
```

The LLM reads this, fixes the offending argument, and retries — completing the self-correction loop required by §2.3.

### 3.4 State & session management (assessment §2.4)

Short-term memory is just `BookingAgent.messages`: an ordered list of dicts with the standard OpenAI role separation (`system`, `user`, `assistant`, `tool`). Tool-call IDs and `tool_call_id` references are preserved so the model can trace which result came from which call. Because the entire history is replayed on every LLM call, no information from earlier turns is lost.

### 3.5 Long-term preference store — bonus (assessment §3)

`PreferenceStore` (in `preferences.py`) persists durable guest preferences to `data/preferences.json`, keyed by normalized guest name.

- **Extraction**: When a session ends, `extract_and_store_preferences()` makes one extra LLM call with `response_format=json_object` to pull short, reusable preferences out of the transcript (`"prefers king bed"`, `"requires wheelchair access"`, etc.) and merges them with any existing profile.
- **Injection**: On the next launch, `main.py` asks for the guest's name. If a profile exists, `greet_returning_guest()` rebuilds the system prompt with a clearly delimited `RETURNING GUEST CONTEXT` block so the LLM can use those preferences naturally — without assuming them.

JSON was chosen over SQLite/Vector DB for full transparency: reviewers can `cat data/preferences.json` to see exactly what the agent has learned.

---

## 4. Assessment Requirements ↔ Code Map

| Requirement               | Where to find it                                                       |
|---------------------------|------------------------------------------------------------------------|
| §2.1 Agentic loop          | `agent.py` → `BookingAgent._run_loop`                                 |
| §2.1 Tool/function calling | `tools.py` → `TOOL_SCHEMAS`; registered via `tools=` parameter         |
| §2.2 Mock tool             | `tools.py` → `check_room_availability`                                 |
| §2.3 Pydantic validation   | `schemas.py` → `BookingSchema` with four `@field_validator`s           |
| §2.3 Self-correction       | `agent.py` → `_dispatch_tool` catches `ValidationError`, returns errors as tool message |
| §2.4 State/session memory  | `agent.py` → `BookingAgent.messages`                                   |
| §2.4 Role separation       | system / user / assistant / tool — see `_run_loop`                     |
| §3 Bonus: persistent store | `preferences.py` → `PreferenceStore` (JSON, keyed by normalized name)  |
| §3 Bonus: context injection| `agent.py` → `greet_returning_guest`                                   |
| §4.3 Session logs          | `session_log.txt`                                                      |

---

## 5. Environment Variables

| Var               | Required | Default         | Notes                                          |
|-------------------|----------|-----------------|------------------------------------------------|
| `OPENAI_API_KEY`  | ✅ yes   | —               | Your OpenAI API key.                           |
| `MODEL`           | no       | `gpt-4o-mini`   | Any tool-calling-capable OpenAI chat model.    |

Put both in a `.env` file; `python-dotenv` loads them at startup.

---

## 6. Design Choices & Trade-offs

- **OpenAI was chosen** for its mature `tools` / `tool_choice` API. The orchestration logic is provider-agnostic — porting to Anthropic, Gemini, or Mistral would only require swapping the API call and the tool-schema shape.
- **JSON file > SQLite for the preference store** because the data is small, append-mostly, and transparency for reviewers outweighs concurrent-write robustness.
- **`tool_choice="auto"`** is intentional: rigid `tool_choice="required"` would defeat the "dynamic orchestration" requirement of §2.1.
- **`max_iters=8`** on the inner loop guards against infinite tool-calling loops while leaving enough headroom for genuine self-correction (typically resolves in 1–2 retries).
- **Returning-guest name is asked up front** rather than auto-detected mid-conversation so the persistent profile is loaded into the *system* prompt before the LLM responds. Detecting it mid-conversation would require mid-flight system-prompt mutation, which is fragile.
