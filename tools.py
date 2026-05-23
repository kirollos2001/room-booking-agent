"""
Mock external-system tool plus the OpenAI-style tool/function schemas
that get registered with the LLM.

Two tools are exposed:
    1. check_room_availability  — required by assessment §2.2
    2. finalize_booking         — invoked by the LLM once all info is gathered;
                                  arguments are run through Pydantic validation
                                  inside the agent loop (assessment §2.3).
"""

from __future__ import annotations

from datetime import datetime
from schemas import ALLOWED_ROOM_TYPES


# ----------------------------------------------------------------------------
# Static, deterministic mock inventory. Easy to flip values to test
# 'Fully Booked' branches.
# ----------------------------------------------------------------------------
_MOCK_INVENTORY: dict[str, dict] = {
    "Single":    {"available": True,  "price_per_night_usd": 80,  "rooms_left": 5},
    "Double":    {"available": True,  "price_per_night_usd": 140, "rooms_left": 3},
    "Suite":     {"available": True,  "price_per_night_usd": 320, "rooms_left": 2},
    "Penthouse": {"available": False, "price_per_night_usd": 950, "rooms_left": 0},
}


def check_room_availability(
    room_type: str,
    check_in_date: str,
    check_out_date: str,
) -> dict:
    """
    Simulated external-system lookup.

    Returns a dict the LLM can read directly. Errors are returned (not raised)
    so the agent loop can surface them back to the model for self-correction.
    """
    if room_type not in ALLOWED_ROOM_TYPES:
        return {
            "status": "error",
            "message": (
                f"Unknown room_type '{room_type}'. "
                f"Must be one of {ALLOWED_ROOM_TYPES}."
            ),
        }

    try:
        ci = datetime.strptime(check_in_date, "%Y-%m-%d").date()
        co = datetime.strptime(check_out_date, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return {
            "status": "error",
            "message": (
                "Dates must be in ISO format YYYY-MM-DD. "
                f"Received check_in_date='{check_in_date}', "
                f"check_out_date='{check_out_date}'."
            ),
        }

    if co <= ci:
        return {
            "status": "error",
            "message": "check_out_date must be strictly after check_in_date.",
        }

    nights = (co - ci).days
    info = _MOCK_INVENTORY[room_type]

    if not info["available"] or info["rooms_left"] <= 0:
        return {
            "status": "Fully Booked",
            "room_type": room_type,
            "check_in_date": check_in_date,
            "check_out_date": check_out_date,
            "message": (
                f"No {room_type} rooms available for the requested dates. "
                f"Consider an alternative room_type."
            ),
        }

    return {
        "status": "Available",
        "room_type": room_type,
        "check_in_date": check_in_date,
        "check_out_date": check_out_date,
        "nights": nights,
        "price_per_night_usd": info["price_per_night_usd"],
        "total_price_usd": nights * info["price_per_night_usd"],
        "rooms_left": info["rooms_left"],
    }


# ----------------------------------------------------------------------------
# OpenAI tool schema definitions — these are what get registered with the LLM.
# ----------------------------------------------------------------------------
TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "check_room_availability",
            "description": (
                "Check if a given room type is available for a date range. "
                "Call this AS SOON AS you have a room_type plus both dates. "
                "Always pass ISO YYYY-MM-DD dates; resolve any relative "
                "phrasing (e.g. 'next Friday') before calling."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "room_type": {
                        "type": "string",
                        "enum": ALLOWED_ROOM_TYPES,
                        "description": (
                            "Room type. Must be exactly one of: "
                            "Single, Double, Suite, Penthouse."
                        ),
                    },
                    "check_in_date": {
                        "type": "string",
                        "description": "Check-in date, ISO YYYY-MM-DD.",
                    },
                    "check_out_date": {
                        "type": "string",
                        "description": "Check-out date, ISO YYYY-MM-DD.",
                    },
                },
                "required": ["room_type", "check_in_date", "check_out_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finalize_booking",
            "description": (
                "Seal and persist the booking. ONLY call this after: "
                "(a) you have collected guest_name with BOTH first and last name, "
                "(b) you have a valid room_type and ISO dates, AND "
                "(c) check_room_availability has returned 'Available' for those "
                "exact parameters. The arguments will be strictly validated; "
                "if the call fails, read the returned error string carefully "
                "and retry with corrected inputs."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "guest_name": {
                        "type": "string",
                        "description": "Full guest name (first and last).",
                    },
                    "room_type": {
                        "type": "string",
                        "enum": ALLOWED_ROOM_TYPES,
                    },
                    "check_in_date": {
                        "type": "string",
                        "description": "ISO YYYY-MM-DD.",
                    },
                    "check_out_date": {
                        "type": "string",
                        "description": "ISO YYYY-MM-DD.",
                    },
                },
                "required": [
                    "guest_name",
                    "room_type",
                    "check_in_date",
                    "check_out_date",
                ],
            },
        },
    },
]
