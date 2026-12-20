
import json
from contextlib import asynccontextmanager
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from app.config import (
    ALLOWED_ORIGINS,
    ARCHIVE_RETENTION_DAYS,
    GROQ_API_KEY,
    GROQ_MODEL,
)
from app.schemas.ingestion import IngestionRequest, RenameRequest
from app.schemas.assistant import AssistantResult, TokenUsage
from app.services.database_service import (
    initialize_database,
    check_database,
    database_kind,
    ensure_conversation,
    add_chat_message,
    get_chat_history,
    list_conversations,
    get_conversation_messages,
    rename_conversation,
    delete_conversation,
    archive_conversation,
    restore_conversation,
    list_archived_conversations,
    purge_expired_archives,
    get_archive_status,
)
from app.services.llm_service import analyze_message
from app.services.response_service import generate_response, stream_response
from app.services.eventease_service import get_vendor_recommendations
from app.utils.token_counter import estimate_tokens


USER_ERROR = (
    "The assistant couldn't answer right now. "
    "Please try again in a moment."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    purge_expired_archives()
    yield


app = FastAPI(
    title="Indigo.ai API",
    description="AI-powered message analysis and contextual assistance.",
    version="4.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type"],
)


@app.get("/")
def root():
    return {"service": app.title, "status": "running"}


@app.get("/health")
def health_check(response: Response):
    database_ok = check_database()

    if not database_ok:
        response.status_code = 503

    return {
        "status": "ok" if database_ok else "error",
        "message": "Indigo.ai API is running",
        "database": database_kind(),
        "database_ok": database_ok,
        "groq_api_key_configured": bool(GROQ_API_KEY),
        "model": GROQ_MODEL,
    }


@app.get("/api/conversations")
def conversations():
    purge_expired_archives()
    return {"items": list_conversations()}


@app.get("/api/conversations/archived")
def archived_conversations():
    purge_expired_archives()
    return {
        "retention_days": ARCHIVE_RETENTION_DAYS,
        "items": list_archived_conversations(),
    }


def _check_conversation_id(session_id: str) -> None:
    try:
        UUID(session_id)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid conversation ID.",
        )


@app.get("/api/conversations/{session_id}/messages")
def conversation_messages(session_id: str):
    _check_conversation_id(session_id)

    return {
        "session_id": session_id,
        "archive": get_archive_status(session_id),
        "items": get_conversation_messages(session_id),
    }


@app.post("/api/conversations/{session_id}/archive")
def archive(session_id: str):
    _check_conversation_id(session_id)

    if not archive_conversation(session_id):
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    return {
        "session_id": session_id,
        **get_archive_status(session_id),
    }


@app.post("/api/conversations/{session_id}/restore")
def restore(session_id: str):
    _check_conversation_id(session_id)

    if not restore_conversation(session_id):
        raise HTTPException(
            status_code=404,
            detail="This chat isn't in the archive.",
        )

    return {
        "session_id": session_id,
        "restored": True,
    }


@app.patch("/api/conversations/{session_id}")
def rename(session_id: str, body: RenameRequest):
    _check_conversation_id(session_id)

    if not rename_conversation(session_id, body.title):
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    return {
        "session_id": session_id,
        "title": body.title,
    }


@app.delete("/api/conversations/{session_id}", status_code=204)
def delete(session_id: str):
    _check_conversation_id(session_id)

    if not delete_conversation(session_id):
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    return Response(status_code=204)


def _classify_and_load_history(
    request: IngestionRequest,
    message: str,
    session_id: str,
    usage: dict,
):
    if not request.incognito:
        ensure_conversation(session_id, message[:70])

    result = analyze_message(message, usage=usage)

    result.token_metadata.estimated_input_tokens = estimate_tokens(message)

    if request.incognito:
        history = [
            turn.model_dump()
            for turn in request.history
        ]
    else:
        history = get_chat_history(session_id)

    return result, history


def _save_exchange(
    request: IngestionRequest,
    session_id: str,
    message: str,
    answer: str,
) -> None:
    if request.incognito:
        return

    add_chat_message(session_id, "user", message)
    add_chat_message(session_id, "assistant", answer)


def _format_price(vendor: dict) -> str:
    minimum = vendor.get("minimum_price")
    maximum = vendor.get("maximum_price")

    if minimum is None and maximum is None:
        return "Not confirmed"

    if minimum is not None and maximum is not None:
        return f"₹{minimum} - ₹{maximum}"

    if minimum is not None:
        return f"Starting from ₹{minimum}"

    return f"Up to ₹{maximum}"


def _format_vendor_response(vendor_result: dict) -> str:
    recommendations = vendor_result.get("recommendations") or []

    if not recommendations:
        message = vendor_result.get("message")

        return (
            "## Vendor recommendations\n\n"
            + (
                str(message)
                if message
                else "No matching vendor recommendations were returned."
            )
        )

    lines = [
        "## EventEase vendor recommendations",
        "",
        "Here are the results returned by the EventEase Recommendation API:",
        "",
    ]

    for vendor in recommendations:
        name = vendor.get("vendor_name") or "Unnamed vendor"

        lines.extend([
            f"### {vendor.get('rank', '')}. {name}",
            "",
        ])

        if vendor.get("category"):
            lines.append(f"- **Category:** {vendor['category']}")

        if vendor.get("location"):
            lines.append(f"- **Location:** {vendor['location']}")

        if vendor.get("rating") is not None:
            lines.append(f"- **Rating:** {vendor['rating']}")

        if vendor.get("recommendation_score") is not None:
            lines.append(
                f"- **Recommendation score:** "
                f"{vendor['recommendation_score']}"
            )

        lines.append(f"- **Price:** {_format_price(vendor)}")

        availability = vendor.get("availability") or "Unconfirmed"
        lines.append(f"- **Availability:** {availability}")

        if vendor.get("status"):
            lines.append(f"- **Status:** {vendor['status']}")

        reasons = vendor.get("reasons") or []

        if reasons:
            lines.append("- **Why it was recommended:**")

            for reason in reasons:
                lines.append(f"  - {reason}")

        lines.append("")

    lines.extend([
        "---",
        "",
        "**Important:** These are research leads, not confirmed bookings.",
        "Pricing and availability must be checked directly with the vendor "
        "before booking.",
    ])

    return "\n".join(lines)


def _get_eventease_answer(result) -> str | None:
    """
    Return a deterministic answer for event-planning requests.

    Returns None for ordinary chat so the existing LLM handles it.
    """

    if result.intent != "event_planning":
        return None

    result.requires_action = True

    required_fields = {
        "category": result.category,
        "location": result.location,
        "event": result.event,
        "guests": result.guests,
    }

    labels = {
        "category": "vendor category",
        "location": "location",
        "event": "event type",
        "guests": "number of guests",
    }

    missing = [
        labels[field]
        for field, value in required_fields.items()
        if value is None or value == ""
    ]

    if missing:
        return (
            "## Let's plan your event\n\n"
            "Please share the following details so I can find matching "
            "vendors:\n\n"
            + "\n".join(f"- {field}" for field in missing)
            + "\n\nYou can also share your budget if you have one."
        )

    try:
        vendor_result = get_vendor_recommendations(
            category=result.category,
            location=result.location,
            event=result.event,
            guests=result.guests,
            budget=result.budget,
            mode="research",
        )

        if not isinstance(vendor_result, dict):
            raise ValueError("Unexpected vendor API response.")

        return _format_vendor_response(vendor_result)

    except Exception as exc:
        print(f"EventEase vendor API error: {exc}")

        return (
            "## Vendor recommendations temporarily unavailable\n\n"
            "I couldn't connect to the EventEase Recommendation API. "
            "Please try again later. I won't provide unverified "
            "alternative vendor names."
        )


@app.post("/api/analyze", response_model=AssistantResult)
def analyze(request: IngestionRequest):
    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=422,
            detail="Message cannot be empty.",
        )

    session_id = request.session_id or str(uuid4())

    try:
        UUID(session_id)
    except ValueError:
        raise HTTPException(
            status_code=422,
            detail="session_id must be a valid UUID.",
        )

    classify_usage = {}
    reply_usage = {}

    try:
        result, history = _classify_and_load_history(
            request,
            message,
            session_id,
            classify_usage,
        )

        response_markdown = _get_eventease_answer(result)

        if response_markdown is None:
            response_markdown = generate_response(
                result,
                history=history,
                current_message=message,
                usage=reply_usage,
            )

        _save_exchange(
            request,
            session_id,
            message,
            response_markdown,
        )

        return AssistantResult(
            **result.model_dump(),
            session_id=session_id,
            response_markdown=response_markdown,
            token_usage=TokenUsage.combine(
                classify_usage,
                reply_usage,
            ),
        )

    except ValidationError as exc:
        print(f"Validation failed for session {session_id}: {exc}")

        raise HTTPException(
            status_code=502,
            detail=USER_ERROR,
        ) from exc

    except Exception as exc:
        print(f"Request failed for session {session_id}: {exc}")

        raise HTTPException(
            status_code=502,
            detail=USER_ERROR,
        ) from exc


def _event(payload: dict) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
    ) + "\n"


@app.post("/api/analyze/stream")
def analyze_stream(request: IngestionRequest):
    classify_usage = {}
    reply_usage = {}

    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=422,
            detail="Message cannot be empty.",
        )

    session_id = request.session_id or str(uuid4())

    try:
        UUID(session_id)
    except ValueError:
        raise HTTPException(
            status_code=422,
            detail="session_id must be a valid UUID.",
        )

    try:
        result, history = _classify_and_load_history(
            request,
            message,
            session_id,
            classify_usage,
        )

        # FIX: Set the action flag before sending the analysis event.
        if result.intent == "event_planning":
            result.requires_action = True

    except Exception as exc:
        print(
            f"Classification failed for session {session_id}: {exc}"
        )

        raise HTTPException(
            status_code=502,
            detail=USER_ERROR,
        ) from exc

    def events():
        yield _event({
            "type": "analysis",
            **result.model_dump(),
            "session_id": session_id,
        })

        parts = []

        try:
            eventease_answer = _get_eventease_answer(result)

            if eventease_answer is not None:
                parts.append(eventease_answer)

                yield _event({
                    "type": "token",
                    "text": eventease_answer,
                })

            else:
                for text in stream_response(
                    result,
                    history=history,
                    current_message=message,
                    usage=reply_usage,
                ):
                    parts.append(text)

                    yield _event({
                        "type": "token",
                        "text": text,
                    })

            answer = "".join(parts).strip()

            if not answer:
                raise ValueError(
                    "The assistant returned an empty response."
                )

            _save_exchange(
                request,
                session_id,
                message,
                answer,
            )

            token_usage = TokenUsage.combine(
                classify_usage,
                reply_usage,
            )

            yield _event({
                "type": "done",
                "session_id": session_id,
                "token_usage": token_usage.model_dump(),
            })

        except Exception as exc:
            print(
                f"Streaming failed for session {session_id}: {exc}"
            )

            yield _event({
                "type": "error",
                "detail": USER_ERROR,
            })

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
