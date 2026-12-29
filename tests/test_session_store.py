import time

import pytest

from api.session_store import SessionCapacityError, SessionStore


def test_session_store_creates_unique_sessions() -> None:
    store = SessionStore()

    with store.session_context() as first_session:
        first_id = first_session.session_id

    with store.session_context() as second_session:
        second_id = second_session.session_id

    assert first_id != second_id


def test_session_store_reuses_existing_session() -> None:
    store = SessionStore()
    session_id = "12345678-1234-5678-1234-567812345678"

    with store.session_context(session_id) as first_session:
        first_session.memory.save_result(42.0)

    with store.session_context(session_id) as second_session:
        assert second_session.session_id == session_id
        assert second_session.memory.get_last_result() == 42.0


def test_session_store_isolates_session_memories() -> None:
    store = SessionStore()

    first_id = "12345678-1234-5678-1234-567812345678"
    second_id = "87654321-4321-8765-4321-876543218765"

    with store.session_context(first_id) as first_session:
        first_session.memory.save_result(10.0)

    with store.session_context(second_id) as second_session:
        assert second_session.memory.get_last_result() is None
        second_session.memory.save_result(20.0)

    with store.session_context(first_id) as first_session:
        assert first_session.memory.get_last_result() == 10.0


def test_session_store_uses_automatic_provider_by_default() -> None:
    store = SessionStore()

    with store.session_context() as session:
        assert session.provider_choice == "automatic"


def test_session_store_isolates_provider_choices() -> None:
    store = SessionStore()

    first_id = "12345678-1234-5678-1234-567812345678"
    second_id = "87654321-4321-8765-4321-876543218765"

    with store.session_context(first_id) as first_session:
        first_session.provider_choice = "gemini"

    with store.session_context(second_id) as second_session:
        assert second_session.provider_choice == "automatic"
        second_session.provider_choice = "ollama"

    with store.session_context(first_id) as first_session:
        assert first_session.provider_choice == "gemini"

    with store.session_context(second_id) as second_session:
        assert second_session.provider_choice == "ollama"


def test_session_store_preserves_provider_choice_when_reusing_session() -> None:
    store = SessionStore()
    session_id = "12345678-1234-5678-1234-567812345678"

    with store.session_context(session_id) as first_session:
        first_session.provider_choice = "gemini"

    with store.session_context(session_id) as second_session:
        assert second_session.provider_choice == "gemini"


@pytest.mark.parametrize(
    "session_id",
    ["invalid-id", "", "not-a-uuid"],
)
def test_session_store_rejects_invalid_session_ids(
    session_id: str,
) -> None:
    store = SessionStore()

    with pytest.raises(ValueError, match="Invalid session identifier"):
        with store.session_context(session_id):
            pass


@pytest.mark.parametrize(
    ("max_sessions", "ttl_seconds"),
    [(0, 1800), (1000, 0), (-1, 1800), (1000, -1)],
)
def test_session_store_rejects_invalid_configuration(
    max_sessions: int,
    ttl_seconds: int,
) -> None:
    with pytest.raises(ValueError):
        SessionStore(
            max_sessions=max_sessions,
            ttl_seconds=ttl_seconds,
        )


def test_session_store_removes_expired_sessions() -> None:
    store = SessionStore(ttl_seconds=10)
    session_id = "12345678-1234-5678-1234-567812345678"

    with store.session_context(session_id) as session:
        pass

    session.last_accessed = time.monotonic() - 11

    with store.session_context() as new_session:
        assert new_session.session_id != session_id

    assert session_id not in store._sessions


def test_session_store_evicts_least_recently_used_session() -> None:
    store = SessionStore(max_sessions=2, ttl_seconds=1800)

    first_id = "12345678-1234-5678-1234-567812345678"
    second_id = "87654321-4321-8765-4321-876543218765"
    third_id = "11111111-2222-3333-4444-555555555555"

    with store.session_context(first_id) as first_session:
        pass

    with store.session_context(second_id) as second_session:
        pass

    first_session.last_accessed = time.monotonic() - 20
    second_session.last_accessed = time.monotonic() - 10

    with store.session_context(third_id):
        pass

    assert first_id not in store._sessions
    assert second_id in store._sessions
    assert third_id in store._sessions


def test_session_store_rejects_new_session_when_all_sessions_are_active() -> None:
    store = SessionStore(max_sessions=1)
    first_id = "12345678-1234-5678-1234-567812345678"
    second_id = "87654321-4321-8765-4321-876543218765"

    with store.session_context(first_id):
        with pytest.raises(SessionCapacityError):
            with store.session_context(second_id):
                pass


def test_session_store_releases_lock_after_exception() -> None:
    store = SessionStore()
    session_id = "12345678-1234-5678-1234-567812345678"

    with pytest.raises(RuntimeError, match="Unexpected error"):
        with store.session_context(session_id):
            raise RuntimeError("Unexpected error")

    with store.session_context(session_id) as session:
        assert session.session_id == session_id
