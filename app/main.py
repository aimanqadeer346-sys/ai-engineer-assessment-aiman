import logging

from fastapi import FastAPI, HTTPException

from app.llm_client import LLMError
from app.orchestrator import answer_question
from app.schemas import AskRequest, AskResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI Glossary & Superhero Chatbot")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest) -> AskResponse:
    try:
        return await answer_question(request.question)
    except LLMError as exc:
        logger.error("LLM call failed: %s", exc)
        raise HTTPException(
            status_code=502,
            detail="The language model service is currently unavailable. Please try again.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error answering question")
        raise HTTPException(status_code=500, detail="Internal server error") from exc
