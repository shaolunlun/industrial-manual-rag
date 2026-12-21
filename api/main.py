"""HTTP API over the RAG assistant and the procedure-deviation agent.

    uv run uvicorn api.main:app --port 8000          (docs at http://localhost:8000/docs)

GET  /health            is the API up, and can it reach the LLM?
POST /ask               question -> answer with page citations, or a refusal
GET  /procedures        the documented procedures the checker knows
POST /check_procedure   what a technician did -> skipped / merged / reordered steps

It serves the default setup chosen in Phase 5: dense bge-small search over 256-token chunks, top 5,
the baseline prompt, the local model. The models are loaded once at startup, not per request.

The endpoints are plain `def`, not `async def`: an answer waits 5-30 s on the LLM, and FastAPI runs
plain functions in a pool of worker threads, so one slow request doesn't block the others. Ollama
itself works on one request at a time, so on this laptop requests mostly wait in its queue.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx
from fastapi import FastAPI, HTTPException, Request
from openai import APIConnectionError, APITimeoutError
from pydantic import BaseModel, Field

from rag.agent import check_procedure, load_procedures, procedure_library
from rag.generate import Answer, answer
from rag.llm import LLM, DailyLimitReached, PromptTruncated
from rag.retrieve import DenseRetriever, Retriever


@dataclass
class Services:
    retriever: Retriever
    llm: LLM
    procedures: dict[str, dict]


@asynccontextmanager
async def lifespan(app: FastAPI):
    retriever = DenseRetriever()  # baseline: bge-small, 256/32 chunks
    retriever.search("warm up", 1)  # load the embedding model now, not in the first request
    procedure_library()  # embed the procedure library once
    app.state.services = Services(retriever, LLM(), {p["id"]: p for p in load_procedures()})
    yield


app = FastAPI(
    title="Industrial manual assistant",
    description="Answers from equipment manuals and safety booklets with page citations, and "
    "checks a described procedure for skipped, merged and reordered steps.",
    version="0.7.0",
    lifespan=lifespan,
)


def services(request: Request) -> Services:
    return request.app.state.services


def llm_errors(error: Exception) -> HTTPException:
    """Turn the ways an LLM call fails into HTTP errors a client can act on."""
    if isinstance(error, APIConnectionError | APITimeoutError):
        return HTTPException(503, "The language model can't be reached. Is Ollama running?")
    if isinstance(error, DailyLimitReached):
        return HTTPException(429, str(error))
    if isinstance(error, PromptTruncated):
        return HTTPException(500, f"The prompt was cut off by the model: {error}")
    raise error


# ------------------------------------------------------------------------------- /health


class Health(BaseModel):
    status: str
    llm_model: str
    llm_reachable: bool
    chunks: int
    procedures: int


@app.get("/health")
def health(request: Request) -> Health:
    s = services(request)
    try:  # OpenAI-compatible servers list their models at /models
        reachable = httpx.get(f"{s.llm.config.base_url}/models", timeout=3).is_success
    except httpx.HTTPError:
        reachable = False
    return Health(
        status="ok", llm_model=s.llm.config.model, llm_reachable=reachable,
        chunks=len(s.retriever.chunks), procedures=len(s.procedures),
    )  # fmt: skip


# ------------------------------------------------------------------------------- /ask


class AskRequest(BaseModel):
    question: str = Field(
        min_length=3, max_length=1000, examples=["What does fault code ocA mean?"]
    )


class Citation(BaseModel):
    number: int = Field(description="The [n] used in the answer text")
    doc_id: str
    title: str
    page: int = Field(description="PDF page, 1-based (for #page=N links)")
    label: str = Field(description="Page number printed on the page; empty if none")
    text: str = Field(description="The cited text, so a reader can check the claim")


class Retrieved(BaseModel):
    chunk_id: str
    doc_id: str
    pages: list[int]
    score: float


class AskResponse(BaseModel):
    answer: str
    refused: bool
    refusal_reason: str = Field(description='"", "low_score", "not_in_sources" or "uncited"')
    citations: list[Citation]
    retrieved: list[Retrieved]
    retrieval_seconds: float
    llm_seconds: float
    model: str


def to_response(a: Answer, model: str) -> AskResponse:
    return AskResponse(
        answer=a.text,
        refused=bool(a.refusal),
        refusal_reason=a.refusal,
        citations=[
            Citation(
                number=c.number,
                doc_id=c.doc_id,
                title=c.title,
                page=c.page,
                label=c.label,
                text=c.text,
            )
            for c in a.citations
        ],
        retrieved=[
            Retrieved(
                chunk_id=h.chunk.id,
                doc_id=h.chunk.doc_id,
                pages=h.chunk.pages,
                score=round(h.score, 4),
            )
            for h in a.hits
        ],
        retrieval_seconds=round(a.retrieval_seconds, 3),
        llm_seconds=round(a.completion.seconds, 2) if a.completion else 0.0,
        model=model,
    )


@app.post("/ask")
def ask(body: AskRequest, request: Request) -> AskResponse:
    s = services(request)
    try:
        result = answer(body.question.strip(), s.retriever, s.llm)
    except Exception as error:  # llm_errors re-raises what it doesn't know
        raise llm_errors(error) from error
    return to_response(result, s.llm.config.model)


# ------------------------------------------------------------------------------- procedures


class Step(BaseModel):
    n: int
    text: str
    page: int


class Procedure(BaseModel):
    id: str
    title: str
    doc_id: str
    pages: list[int]
    ordered: bool = Field(description="False: a checklist without a required order")
    steps: list[Step]


@app.get("/procedures")
def procedures(request: Request) -> list[Procedure]:
    return [Procedure(**p) for p in services(request).procedures.values()]


class CheckRequest(BaseModel):
    actions: list[str] = Field(
        min_length=1,
        max_length=30,
        description="What the technician did, one action per item, in time order",
        examples=[["Shut the press down", "Locked and tagged the disconnect", "Pressed start"]],
    )
    task: str = Field("", max_length=200, description="Optional: the task in the user's words")
    procedure_id: str | None = Field(
        None,
        description="Optional: compare with this procedure instead of finding one (see "
        "GET /procedures). Finding it is the agent's weakest step, so a UI should let the user "
        "confirm or change it.",
    )


class Deviation(BaseModel):
    type: str = Field(description='"skipped", "merged" or "reordered"')
    steps: list[int] = Field(description="Numbers of the documented steps")
    explanation: str
    pages: list[int]


class MatchedProcedure(BaseModel):
    id: str
    title: str
    doc_id: str
    pages: list[int]
    ordered: bool


class CheckResponse(BaseModel):
    procedure: MatchedProcedure | None = Field(description="None: no documented procedure matched")
    chosen_by: str = Field(description='"user" (procedure_id given) or "agent"')
    deviations: list[Deviation]
    alignment: list[list[int]] = Field(description="For each action, the steps it performs")
    message: str = ""
    llm_calls: int
    seconds: float
    model: str


@app.post("/check_procedure")
def check(body: CheckRequest, request: Request) -> CheckResponse:
    s = services(request)
    actions = [a.strip() for a in body.actions if a.strip()]
    if not actions:
        raise HTTPException(422, "Describe at least one action.")
    procedure = None
    if body.procedure_id is not None:
        procedure = s.procedures.get(body.procedure_id)
        if procedure is None:
            raise HTTPException(404, f"No procedure {body.procedure_id!r}: see GET /procedures")
    try:
        report = check_procedure(actions, task=body.task, procedure=procedure, llm=s.llm)
    except Exception as error:  # llm_errors re-raises what it doesn't know
        raise llm_errors(error) from error
    return CheckResponse(
        procedure=report["procedure"],
        chosen_by="user" if procedure else "agent",
        deviations=[
            Deviation(**{k: d[k] for k in ("type", "steps", "explanation", "pages")})
            for d in report["deviations"]
        ],
        alignment=report["alignment"],
        message=report.get("message", ""),
        llm_calls=report["llm_calls"],
        seconds=report["seconds"],
        model=s.llm.config.model,
    )
