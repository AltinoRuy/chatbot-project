"""Tests for the chatbot HTTP API."""

from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from api import main
from api.session_store import SessionCapacityError, SessionStore


@pytest.fixture
def client(monkeypatch):
    """Create an isolated API client for each test."""
    monkeypatch.setattr(main, "session_store", SessionStore())
    return TestClient(main.app)


@pytest.fixture
def mock_provider(monkeypatch):
    """Replace provider creation with a mock."""
    provider = Mock()
    monkeypatch.setattr(main, "get_provider", Mock(return_value=provider))
    return provider


def test_health_check_returns_success(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_returns_response_and_session_id(
    client,
    mock_provider,
    monkeypatch,
):
    process_message = Mock(return_value="Hello!")
    monkeypatch.setattr(main, "process_message", process_message)

    response = client.post(
        "/api/chat",
        json={"message": "Hello"},
    )

    assert response.status_code == 200

    data = response.json()
    assert data["response"] == "Hello!"
    assert data["provider_choice"] == "automatic"
    assert data["session_id"]

    process_message.assert_called_once_with(
        "Hello",
        main.session_store._sessions[data["session_id"]].memory,
        provider=mock_provider,
    )


def test_chat_reuses_session_and_provider_choice(
    client,
    mock_provider,
    monkeypatch,
):
    process_message = Mock(return_value="Response")
    monkeypatch.setattr(main, "process_message", process_message)

    first_response = client.post(
        "/api/chat",
        json={
            "message": "First message",
            "provider_choice": "gemini",
        },
    )

    session_id = first_response.json()["session_id"]

    second_response = client.post(
        "/api/chat",
        json={
            "message": "Second message",
            "session_id": session_id,
        },
    )

    assert first_response.status_code == 200
    assert second_response.status_code == 200
    assert second_response.json()["session_id"] == session_id
    assert second_response.json()["provider_choice"] == "gemini"

    assert process_message.call_count == 2
    assert process_message.call_args.args[1] is (
        main.session_store._sessions[session_id].memory
    )


def test_chat_keeps_sessions_isolated(
    client,
    monkeypatch,
):
    process_message = Mock(return_value="Response")
    monkeypatch.setattr(main, "process_message", process_message)

    first_response = client.post(
        "/api/chat",
        json={"message": "First session"},
    )

    second_response = client.post(
        "/api/chat",
        json={"message": "Second session"},
    )

    first_session_id = first_response.json()["session_id"]
    second_session_id = second_response.json()["session_id"]

    assert first_session_id != second_session_id

    first_memory = main.session_store._sessions[first_session_id].memory
    second_memory = main.session_store._sessions[second_session_id].memory

    assert first_memory is not second_memory


def test_chat_rejects_unsupported_provider(
    client,
    monkeypatch,
):
    get_provider = Mock(side_effect=ValueError("Unsupported provider choice."))
    monkeypatch.setattr(main, "get_provider", get_provider)

    response = client.post(
        "/api/chat",
        json={
            "message": "Hello",
            "provider_choice": "unsupported",
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Unsupported provider choice."


def test_chat_rejects_invalid_session_id(client):
    response = client.post(
        "/api/chat",
        json={
            "message": "Hello",
            "session_id": "invalid-session-id",
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid session identifier."


def test_chat_rejects_empty_message(client):
    response = client.post(
        "/api/chat",
        json={"message": ""},
    )

    assert response.status_code == 422


def test_chat_returns_service_unavailable_when_session_capacity_is_reached(
    client,
    monkeypatch,
):
    session_store = Mock()
    session_store.session_context.side_effect = SessionCapacityError(
        "Session capacity reached."
    )
    monkeypatch.setattr(main, "session_store", session_store)

    response = client.post(
        "/api/chat",
        json={"message": "Hello"},
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "The server has reached its session capacity."}

    session_store.session_context.assert_called_once_with(None)
