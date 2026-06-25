from pydantic import BaseModel, Field


class RagIndexResponse(BaseModel):
    indexed: int
    collection_name: str
    index_seconds: float


class RagQueryRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)


class RetrievedDoc(BaseModel):
    id: str
    text: str
    law_reference: str
    article_number: str
    thematic_tag: str
    distance: float | None = None


class RagQueryResponse(BaseModel):
    query: str
    retrieved_docs: list[RetrievedDoc]
    answer: str
    generation_seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class RagLoadResponse(BaseModel):
    model_ready: bool
    rag_base_model: str
    message: str
    load_seconds: float | None = None


class RagStatusResponse(BaseModel):
    retriever_ready: bool
    model_ready: bool
    doc_count: int
    collection_name: str
    embedding_model: str
    rag_base_model: str
