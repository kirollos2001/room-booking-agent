"""
Core agentic loop (assessment §2.1, §2.3, §2.4).

Design notes
------------
- The agent never asks for all fields up front. It lets the LLM decide
  what's missing based on the conversation and the registered tools.
- Tools are wired via native OpenAI tool/function calling.
- After each assistant turn that contains tool_calls, we execute every tool,
  feed the JSON results back into the message list with role='tool', and
  loop the LLM again until it returns a plain text message.
- Pydantic validation runs on finalize_booking. If validation fails we DO
  NOT raise; we return the error string as the tool response so the model
  can self-correct (assessment §2.3).
- Short-term memory is just `self.messages`, preserving the role separation
  ('system' / 'user' / 'assistant' / 'tool') required by §2.4.
- At end-of-session, a second LLM call extracts durable preferences and
  persists them via PreferenceStore (Bonus §3). On a subsequent session,
  greet_returning_guest() injects the profile into the system prompt.
"""

from __future__ import annotations

import json
import os
from datetime import date
from typing import Optional

from openai import OpenAI
from pydantic import ValidationError

from preferences import PreferenceStore
from schemas import ALLOWED_ROOM_TYPES, BookingSchema
from tools import TOOL_SCHEMAS, check_room_availability


SYSTEM_PROMPT_BASE = """You are a focused Hotel Room Booking Concierge agent.

STRICT SCOPE
- You handle ONLY hotel room booking.
- If the user asks about flights, restaurants, tours, car rentals, sightseeing,
  or anything outside hotel rooms, politely refuse and steer back to room booking.

CONVERSATION STYLE
- Concise, warm, professional. One or two sentences per turn unless summarizing.
- Do NOT recite a rigid checklist. Engage naturally and only ask for what is
  actually missing.
- Ask at most one or two clarifying questions per turn.

TOOLS YOU CAN CALL
1) check_room_availability(room_type, check_in_date, check_out_date)
   - Call this AS SOON AS you have a candidate room_type and both dates.
   - Always pass dates as ISO YYYY-MM-DD.

2) finalize_booking(guest_name, room_type, check_in_date, check_out_date)
   - Call ONLY when ALL of these are true:
       a. You have the guest's full name (first AND last).
       b. room_type is exactly one of: Single, Double, Suite, Penthouse.
       c. Both dates are ISO YYYY-MM-DD; check_in is today or future;
          check_out is strictly after check_in.
       d. check_room_availability has returned 'Available' for those
          exact parameters in this conversation.

DATE NORMALIZATION
- The user may say "tomorrow", "next Friday", "Dec 25", "the 5th". You must
  resolve them to ISO YYYY-MM-DD using TODAY'S DATE provided below BEFORE
  calling any tool.
- Never pass a non-ISO date to a tool.

ROOM TYPE NORMALIZATION
- Allowed values: Single, Double, Suite, Penthouse (exact capitalization).
- Map close variants ("a suite room" -> "Suite"). If the user requests a
  type not on the list ("Family"), explain the allowed options and propose
  the closest fit.

SELF-CORRECTION
- If a tool call returns an error or validation_error, read the message
  carefully, fix your arguments, and retry. Retry at most twice before
  asking the user for clarification.

WHEN A BOOKING IS SEALED
- Confirm with a short, friendly summary: guest_name, room_type, dates,
  total price (if you have it). Then ask if there's anything else.
"""


class BookingAgent:
    """Stateful agent that runs a conversational booking loop."""

    def __init__(
        self,
        model: Optional[str] = None,
        client: Optional[OpenAI] = None,
        preference_store: Optional[PreferenceStore] = None,
        today_iso: Optional[str] = None,
    ):
        self.client = client or OpenAI()
        self.model = model or os.getenv("MODEL", "gpt-4o-mini")
        self.prefs = preference_store or PreferenceStore()
        self.today_iso = today_iso or date.today().isoformat()

        self.messages: list[dict] = []
        self.finalized_booking: Optional[dict] = None
        self._loaded_profile: Optional[dict] = None
        self._returning_guest_name: Optional[str] = None

        self._init_system_prompt()

    # ------------------------------------------------------------------ setup
    def _build_system_prompt(self, profile_block: str = "") -> str:
        prompt = SYSTEM_PROMPT_BASE + f"\n\nTODAY'S DATE: {self.today_iso}\n"
        prompt += f"ALLOWED ROOM TYPES: {ALLOWED_ROOM_TYPES}\n"
        if profile_block:
            prompt += (
                "\nRETURNING GUEST CONTEXT — use these naturally if the user "
                "wants similar arrangements, but do not assume; confirm if "
                "ambiguous:\n" + profile_block + "\n"
            )
        return prompt

    def _init_system_prompt(self, profile_block: str = "") -> None:
        self.messages = [
            {"role": "system", "content": self._build_system_prompt(profile_block)}
        ]

    # ------------------------------------------------------------ public API
    def greet_returning_guest(self, guest_name: str) -> Optional[str]:
        """
        Look up the persistent store and inject the profile into the system
        prompt if found. Returns the injected block (or None if no profile).
        """
        profile = self.prefs.get_profile(guest_name)
        if not profile:
            return None

        self._loaded_profile = profile
        self._returning_guest_name = guest_name

        lines = [f"- guest_name: {profile.get('guest_name', guest_name)}"]
        prefs_list = profile.get("preferences", [])
        if prefs_list:
            lines.append("- known_preferences:")
            for p in prefs_list:
                lines.append(f"    * {p}")
        bookings = profile.get("bookings", [])
        if bookings:
            last = bookings[-1]
            lines.append(f"- most_recent_booking: {json.dumps(last)}")
        block = "\n".join(lines)
        self._init_system_prompt(profile_block=block)
        return block

    def chat(self, user_input: str) -> str:
        """Process one user turn and return the assistant's text reply."""
        self.messages.append({"role": "user", "content": user_input})
        return self._run_loop()

    # ----------------------------------------------------------- core loop
    def _run_loop(self, max_iters: int = 8) -> str:
        """
        Inner agentic loop. Returns when the LLM produces a final assistant
        message with no tool_calls, or when max_iters is hit.
        """
        for _ in range(max_iters):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
            )
            msg = response.choices[0].message

            # Persist the assistant turn (including any tool_calls) into history
            assistant_record: dict = {
                "role": "assistant",
                "content": msg.content or "",
            }
            if msg.tool_calls:
                assistant_record["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ]
            self.messages.append(assistant_record)

            # No tool calls -> this is the user-facing reply. End of turn.
            if not msg.tool_calls:
                return msg.content or ""

            # Otherwise execute each tool call and feed the result back.
            for tc in msg.tool_calls:
                tool_name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError as e:
                    tool_result = {
                        "status": "error",
                        "message": f"Could not parse tool arguments as JSON: {e}",
                    }
                else:
                    tool_result = self._dispatch_tool(tool_name, args)

                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tool_name,
                        "content": json.dumps(tool_result),
                    }
                )
            # Loop back so the LLM can react to the tool results.

        return "[Agent reached max tool-loop iterations without a final reply.]"

    # -------------------------------------------------------- tool dispatch
    def _dispatch_tool(self, name: str, args: dict) -> dict:
        if name == "check_room_availability":
            try:
                return check_room_availability(**args)
            except TypeError as e:
                return {"status": "error", "message": f"Bad arguments: {e}"}

        if name == "finalize_booking":
            try:
                validated = BookingSchema(**args)
                self.finalized_booking = validated.model_dump()
                return {
                    "status": "sealed",
                    "booking": self.finalized_booking,
                    "message": "Booking validated and sealed successfully.",
                }
            except ValidationError as ve:
                # Self-correction: surface the raw, structured error so the
                # LLM can read it and retry. (Assessment §2.3.)
                return {
                    "status": "validation_error",
                    "errors": ve.errors(include_url=False),
                    "hint": (
                        "Re-read each error, fix the offending argument, "
                        "and call finalize_booking again."
                    ),
                }
            except TypeError as e:
                return {"status": "error", "message": f"Bad arguments: {e}"}

        return {"status": "error", "message": f"Unknown tool '{name}'."}

    # ------------------------------------------- end-of-session persistence
    def extract_and_store_preferences(self) -> dict:
        """
        At the end of a session, ask the LLM to summarize durable guest
        preferences from the conversation, then persist them.
        """
        guest_name_hint = (
            (self.finalized_booking or {}).get("guest_name")
            or self._returning_guest_name
        )

        # Compact transcript: only user + assistant content matters here.
        transcript = [
            {"role": m["role"], "content": m["content"]}
            for m in self.messages
            if m.get("role") in ("user", "assistant") and m.get("content")
        ]

        extraction_messages = [
            {
                "role": "system",
                "content": (
                    "You extract DURABLE, REUSABLE guest preferences from a "
                    "hotel booking conversation. Return ONLY valid JSON in "
                    "this shape:\n"
                    '{"guest_name": "<full name or null>", '
                    '"preferences": ["short preference", ...]}\n\n'
                    "Rules:\n"
                    "- Preferences must be short atomic facts useful next "
                    "time: e.g. 'prefers king bed', 'requires wheelchair "
                    "access', 'prefers high floor', 'vegetarian breakfast', "
                    "'travels for business'.\n"
                    "- DO NOT include transient info: specific dates, this "
                    "booking's room type/total price, the city, etc.\n"
                    "- If nothing durable was expressed, return "
                    '{"guest_name": ..., "preferences": []}.'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Guest name hint: {guest_name_hint}\n\n"
                    "Transcript (JSON):\n" + json.dumps(transcript)
                ),
            },
        ]

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=extraction_messages,
                response_format={"type": "json_object"},
            )
            extracted = json.loads(resp.choices[0].message.content or "{}")
        except Exception as e:  # noqa: BLE001 — extraction is best-effort
            return {"saved": False, "error": f"Extraction failed: {e}"}

        guest_name = extracted.get("guest_name") or guest_name_hint
        preferences = extracted.get("preferences") or []

        if not guest_name:
            return {"saved": False, "reason": "no guest_name available"}

        return self.prefs.save_preferences(
            guest_name=guest_name,
            preferences=preferences,
            last_booking=self.finalized_booking,
        )
