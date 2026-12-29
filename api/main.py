"""HTTP API for the chatbot application."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from api.session_store import SessionCapacityError, SessionStore
from llm.provider_factory import get_provider
from services.orchestrator import process_message

app = FastAPI(
    title="Chatbot API",
    description="HTTP interface for the chatbot application.",
    version="1.0.0",
)

session_store = SessionStore()


class ChatRequest(BaseModel):
    """Request body for a chatbot message."""

    message: str = Field(min_length=1, max_length=10000)
    session_id: str | None = None
    provider_choice: str | None = Field(
        default=None,
        min_length=1,
        max_length=32,
    )


class ChatResponse(BaseModel):
    """Response body returned after processing a message."""

    response: str
    session_id: str
    provider_choice: str


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return the API health status."""
    return {"status": "ok"}


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Process a chatbot message within an isolated session."""
    try:
        with session_store.session_context(request.session_id) as session:
            provider_choice = (
                request.provider_choice.strip().lower()
                if request.provider_choice is not None
                else session.provider_choice
            )

            try:
                provider = get_provider(provider_choice)
            except ValueError as error:
                raise HTTPException(
                    status_code=422,
                    detail=str(error),
                ) from error

            session.provider_choice = provider_choice

            response = process_message(
                request.message,
                session.memory,
                provider=provider,
            )

            return ChatResponse(
                response=response,
                session_id=session.session_id,
                provider_choice=session.provider_choice,
            )

    except SessionCapacityError as error:
        raise HTTPException(
            status_code=503,
            detail="The server has reached its session capacity.",
        ) from error

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error
