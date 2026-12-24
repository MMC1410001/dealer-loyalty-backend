"""Service layer for chat sessions, transcripts, and feedback persistence.

Wraps ``backend.src.storage.session_store`` (Mongo) with dict shapes expected by FastAPI response models.
Routers should translate **404** when ``get_session_messages`` returns ``None``.
"""

import logging
from typing import Dict, List, Optional

from backend.src.config.settings import settings as app_settings
from backend.src.storage.session_store import get_session_store

logger = logging.getLogger(__name__)


class SessionService:
    """CRUD-style operations on sessions and Q&A rows used by ``chat`` and ``feedback`` routers."""

    def __init__(self):
        self.session_store = get_session_store()

    def get_user_sessions(self, user_id: str, limit: int = 10) -> List[Dict]:
        """Return recent sessions for ``user_id`` as plain dicts (see ``SessionResponse`` fields)."""
        try:
            sessions = self.session_store.get_user_sessions(user_id, limit=limit)
            return [
                {
                    "id": session.id,
                    "user_id": session.user_id,
                    "persona": session.persona,
                    "title": session.title,
                    "started_at": session.started_at,
                    "updated_at": session.updated_at,
                    "is_active": session.is_active,
                    "message_count": session.message_count
                }
                for session in sessions
            ]
        except Exception as e:
            logger.error(f"Failed to get user sessions: {e}")
            raise

    def create_session(self, user_id: str, persona: str) -> Dict:
        """Create a new session and return its metadata dict."""
        try:
            session = self.session_store.create_session(user_id, persona)
            return {
                "id": session.id,
                "user_id": session.user_id,
                "persona": session.persona,
                "title": session.title,
                "started_at": session.started_at,
                "updated_at": session.updated_at,
                "is_active": session.is_active,
                "message_count": session.message_count
            }
        except Exception as e:
            logger.error(f"Failed to create session: {e}")
            raise

    def get_session_messages(
        self, session_id: str, limit_pairs: Optional[int] = None
    ) -> Optional[List[Dict]]:
        """Return messages for ``session_id``, or ``None`` if the session does not exist."""
        try:
            if self.session_store.get_session(session_id) is None:
                return None
            default_cap = int(getattr(app_settings, "SESSION_API_MESSAGES_MAX_PAIRS", 0) or 0)
            effective_limit = limit_pairs
            if effective_limit is None and default_cap > 0:
                effective_limit = default_cap
            qa_pairs = self.session_store.get_session_messages(
                session_id, max_pairs=effective_limit
            )

            messages = []
            for qa in qa_pairs:
                messages.append({
                    "role": "user",
                    "content": qa.question.content,
                })
                messages.append({
                    "role": "assistant",
                    "content": qa.response.content,
                    "message_id": qa.id,
                    "citations": [s.to_citation() for s in qa.sources] if qa.sources else [],
                    "metadata": {
                        "query_type": qa.analytics.query_type if qa.analytics else None,
                        "confidence": qa.analytics.final_confidence if qa.analytics else None,
                        "feedback_rating": qa.feedback.rating if qa.feedback else None,
                        **(qa.metadata or {})
                    }
                })

            return messages
        except Exception as e:
            logger.error(f"Failed to get session messages: {e}")
            raise

    def get_session_memory(self, session_id: str) -> Optional[Dict]:
        """Return serialized session memory for agent use, or ``None`` if missing."""
        try:
            memory = self.session_store.get_session_memory(session_id)
            if memory:
                return memory.to_dict()
            return None
        except Exception as e:
            logger.error(f"Failed to get session memory: {e}")
            return None

    def rename_session(self, session_id: str, title: str) -> bool:
        """Return ``True`` if a row was updated, ``False`` if session id does not exist."""
        try:
            return bool(self.session_store.update_session_title(session_id, title))
        except Exception as e:
            logger.error(f"Failed to rename session: {e}")
            raise

    def archive_session(self, session_id: str) -> bool:
        """Soft-delete session. Returns ``False`` if id unknown."""
        try:
            return bool(self.session_store.archive_session(session_id))
        except Exception as e:
            logger.error(f"Failed to archive session: {e}")
            raise

    def update_feedback(self, message_id: str, rating: str) -> bool:
        """Persist rating for assistant message id. May raise on store errors."""
        try:
            self.session_store.update_feedback(message_id, rating)
            return True
        except Exception as e:
            logger.error(f"Failed to update feedback: {e}")
            raise


_session_service_instance = None


def get_session_service() -> SessionService:
    """Process-wide singleton used by routers (lazy init)."""
    global _session_service_instance
    if _session_service_instance is None:
        _session_service_instance = SessionService()
    return _session_service_instance
