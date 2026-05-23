"""
Pydantic models that enforce the booking schema described in the assessment.

Mandatory fields (see brief §2.3):
    - guest_name      : non-empty, must include first AND last name
    - room_type       : exact match from {Single, Double, Suite, Penthouse}
    - check_in_date   : ISO YYYY-MM-DD, must be today or future
    - check_out_date  : ISO YYYY-MM-DD, strictly after check_in_date
"""

from __future__ import annotations

from datetime import date, datetime
from pydantic import BaseModel, Field, ValidationInfo, field_validator

ALLOWED_ROOM_TYPES: list[str] = ["Single", "Double", "Suite", "Penthouse"]


class BookingSchema(BaseModel):
    """Validated, sealed hotel-room booking record."""

    guest_name: str = Field(..., description="Full guest name (first and last).")
    room_type: str = Field(..., description="One of Single, Double, Suite, Penthouse.")
    check_in_date: str = Field(..., description="ISO date YYYY-MM-DD.")
    check_out_date: str = Field(..., description="ISO date YYYY-MM-DD.")

    # ---- guest_name --------------------------------------------------------
    @field_validator("guest_name")
    @classmethod
    def _validate_guest_name(cls, v: str) -> str:
        if v is None or not str(v).strip():
            raise ValueError("guest_name cannot be empty.")
        parts = str(v).strip().split()
        if len(parts) < 2:
            raise ValueError(
                "guest_name must contain BOTH a first name and a last name "
                f"(received: '{v}')."
            )
        return " ".join(parts)

    # ---- room_type ---------------------------------------------------------
    @field_validator("room_type")
    @classmethod
    def _validate_room_type(cls, v: str) -> str:
        if v not in ALLOWED_ROOM_TYPES:
            raise ValueError(
                f"room_type must be exactly one of {ALLOWED_ROOM_TYPES} "
                f"(received: '{v}'). Watch capitalization."
            )
        return v

    # ---- check_in_date -----------------------------------------------------
    @field_validator("check_in_date")
    @classmethod
    def _validate_check_in(cls, v: str) -> str:
        try:
            parsed = datetime.strptime(v, "%Y-%m-%d").date()
        except (ValueError, TypeError):
            raise ValueError(
                f"check_in_date must be ISO format YYYY-MM-DD "
                f"(received: '{v}'). Resolve any relative date like "
                f"'next Friday' to an absolute ISO date before submitting."
            )
        if parsed < date.today():
            raise ValueError(
                f"check_in_date must be today or a future date "
                f"(received: '{v}', today is {date.today().isoformat()})."
            )
        return v

    # ---- check_out_date ----------------------------------------------------
    @field_validator("check_out_date")
    @classmethod
    def _validate_check_out(cls, v: str, info: ValidationInfo) -> str:
        try:
            co = datetime.strptime(v, "%Y-%m-%d").date()
        except (ValueError, TypeError):
            raise ValueError(
                f"check_out_date must be ISO format YYYY-MM-DD "
                f"(received: '{v}')."
            )
        check_in = info.data.get("check_in_date")
        if check_in:
            try:
                ci = datetime.strptime(check_in, "%Y-%m-%d").date()
            except ValueError:
                # If check_in failed its own validation, that error is already raised.
                return v
            if co <= ci:
                raise ValueError(
                    f"check_out_date ({v}) must be strictly AFTER "
                    f"check_in_date ({check_in})."
                )
        return v
