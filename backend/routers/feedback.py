"""Feedback API: attach helpful / not_helpful to an assistant message.

**message_id** must match the `message_id` returned on assistant turns from chat (`QueryResponse` or stream final).

**QA**: **400** for invalid `rating`; **500** when persistence fails (see router implementation).

When `API_REQUIRE_JWT=true`, include Bearer JWT on requests.
"""

import logging

from fastapi import APIRouter, HTTPException, Request, status

from backend.models.requests import FeedbackRequest
from backend.models.responses import FeedbackResponse
from backend.security.resource_auth import require_message_owner
from backend.services.session_service import get_session_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/feedback", tags=["feedback"])


@router.post(
    "/{message_id}",
    response_model=FeedbackResponse,
    summary="Rate an assistant message",
)
async def submit_feedback(http_request: Request, message_id: str, request: FeedbackRequest):
    """Persist ``rating`` for the assistant Q&A row identified by ``message_id``."""
    try:
        require_message_owner(http_request, message_id)
        session_service = get_session_service()

        if request.rating not in ["helpful", "not_helpful"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid rating. Must be 'helpful' or 'not_helpful'"
            )

        success = session_service.update_feedback(message_id, request.rating)

        if success:
            return FeedbackResponse(
                success=True,
                message="Feedback submitted successfully"
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to submit feedback"
            )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to submit feedback: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )
