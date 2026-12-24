"""Conversation storage module for persistence and analytics.

Uses MongoDB for storage with Q&A pair documents.
Viewable via MongoDB Compass.
"""

from .session_store import get_session_store, SessionStore
from .models import (
    User,
    Session,
    QAPair,
    Question,
    Response,
    Source,
    Analytics,
    Feedback,
    Debug,
    DisplayInfo,
    TokenUsage,
    LatencyBreakdown,
    ArchivedSession,
    ConversationHistoryItem,
    ConversationMemory,
    ConversationSummaryRecord,
)

__all__ = [
    # Store
    "get_session_store",
    "SessionStore",
    # Models
    "User",
    "Session",
    "QAPair",
    "Question",
    "Response",
    "Source",
    "Analytics",
    "Feedback",
    "Debug",
    "DisplayInfo",
    "TokenUsage",
    "LatencyBreakdown",
    "ArchivedSession",
    "ConversationHistoryItem",
    "ConversationMemory",
    "ConversationSummaryRecord",
]
