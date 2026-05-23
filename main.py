"""
Interactive CLI for the Hotel Room Booking Concierge.

Run:
    export OPENAI_API_KEY=sk-...          # or put it in .env
    python main.py
"""

from __future__ import annotations

import json
import os
import sys

from dotenv import load_dotenv

from agent import BookingAgent
from preferences import PreferenceStore


BANNER = "=" * 64
GREETING = (
    "Hello! I'm your hotel room booking concierge. "
    "I can check availability and finalize a reservation for you. "
    "What can I help you with today?"
)


def main() -> int:
    load_dotenv()

    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY is not set. "
              "Add it to your environment or a .env file.", file=sys.stderr)
        return 1

    prefs = PreferenceStore()
    agent = BookingAgent(preference_store=prefs)

    print(BANNER)
    print("  Hotel Room Booking Concierge")
    print(BANNER)
    print("Type 'quit' or 'exit' to end the session.\n")

    # Returning-guest fast path (Bonus §3 context injection)
    returning = input(
        "If you're a returning guest, enter your full name "
        "(or press Enter to skip): "
    ).strip()
    if returning:
        injected = agent.greet_returning_guest(returning)
        if injected:
            print(f"\n[System] Welcome back. Loaded profile:\n{injected}\n")
        else:
            print(f"\n[System] No profile found for '{returning}'. "
                  f"Continuing as a new guest.\n")
    else:
        print()

    # Agent greets first (no API call wasted on a "hi")
    print(f"Agent: {GREETING}\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "bye"}:
            break

        reply = agent.chat(user_input)
        print(f"\nAgent: {reply}\n")

        if agent.finalized_booking:
            print(BANNER)
            print("BOOKING SEALED:")
            print(json.dumps(agent.finalized_booking, indent=2))
            print(BANNER)
            cont = input("\nAnything else? (y/N): ").strip().lower()
            if cont not in {"y", "yes"}:
                break

    # End-of-session preference extraction (Bonus §3)
    print("\n[System] Extracting durable preferences for future sessions...")
    result = agent.extract_and_store_preferences()
    print(f"[System] Preference store result: {json.dumps(result, indent=2)}")
    print("\nGoodbye!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
