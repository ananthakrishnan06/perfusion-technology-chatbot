import logging
from fastapi import APIRouter, Depends, HTTPException, status
from schemas.chat import MCQRequest, MCQResponse
from services.chat_service import ChatService
from generation.groq_client import GroqConfigurationError, GroqAPIError
from generation.gemini_client import GeminiConfigurationError, GeminiAPIError
from api.dependencies import get_chat_service

from api.usage_limits import check_ai_quota

logger = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(check_ai_quota)], prefix="/study", tags=["Study & MCQs"])


@router.post(
    "/mcq",
    response_model=MCQResponse,
    summary="Generate evidence-grounded multiple-choice study questions"
)
def generate_study_mcq(
    request: MCQRequest,
    chat_service: ChatService = Depends(get_chat_service)
):
    """
    Generate multiple-choice questions on a perfusion topic derived from indexed PDF evidence.
    
    Returns 4 answer choices, the correct option, educational explanation, and citations.
    If evidence is insufficient, returns an explicit insufficient evidence notice.
    """
    try:
        response = chat_service.generate_study_mcqs(request)
        if response.insufficient_evidence:
            return response
        return response
    except (GroqConfigurationError, GeminiConfigurationError) as ge:
        logger.error(f"LLM configuration error in generate_study_mcq: {ge}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI study question service is not properly configured. Please contact the administrator."
        )
    except (GroqAPIError, GeminiAPIError) as ae:
        logger.error(f"LLM generation error in generate_study_mcq: {ae}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="AI study question generation encountered an upstream provider error. Please try again."
        )
    except Exception as e:
        logger.error(f"Unhandled error in generate_study_mcq: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while generating study questions. Please try again."
        )

