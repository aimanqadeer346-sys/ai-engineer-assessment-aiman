from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be blank")
        return stripped


class Source(BaseModel):
    type: str  # "glossary" | "superhero" | "llm_general_knowledge" | "none"
    detail: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
