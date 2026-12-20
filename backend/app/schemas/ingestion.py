
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


Intent = Literal[
    "greeting",
    "order_tracking",
    "payment_issue",
    "current_time",
    "general_question",
    "event_planning",
    "unknown",
]

RiskProfile = Literal["low", "medium", "high", "unknown"]
Priority = Literal["low", "medium", "high"]


class ChatTurn(BaseModel):
    """One earlier message, sent by the browser in incognito mode."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20000)


class IngestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incognito: bool = Field(default=False)

    history: list[ChatTurn] = Field(
        default_factory=list,
        max_length=12,
    )

    session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        description="Optional conversation session identifier",
    )

    message: str = Field(
        min_length=1,
        max_length=5000,
        description="The user's original message.",
    )

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Message cannot contain only whitespace.")
        return value


class RenameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=100)

    @field_validator("title")
    @classmethod
    def title_must_not_be_blank(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("Title cannot be empty.")
        return value


class TokenMetadata(BaseModel):
    estimated_input_tokens: int = Field(default=0, ge=0)
    note: str = "Estimated locally; may differ from provider token counts."


class IngestionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Intent
    risk_profile: RiskProfile
    priority: Priority
    requires_action: bool
    summary: str = Field(min_length=1, max_length=500)

    # EventEase Buddy fields. These remain optional for ordinary chat messages.
    category: str | None = Field(default=None, max_length=100)
    location: str | None = Field(default=None, max_length=150)
    event: str | None = Field(default=None, max_length=100)
    guests: int | None = Field(default=None, gt=0)
    budget: float | None = Field(default=None, gt=0)

    token_metadata: TokenMetadata = Field(default_factory=TokenMetadata)
