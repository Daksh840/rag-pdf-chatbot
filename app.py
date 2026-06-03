"""
RAG chatbot backend. FastAPI + Groq for streaming answers
over a single source PDF.
"""

import asyncio
import glob
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator, List, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from groq import AsyncGroq, APIStatusError

from rag_engine import RAGIndex

load_dotenv()

BASE_DIR = Path(__file__).parent
PDF_PATTERN = str(BASE_DIR / "*.pdf")
TEMPLATES = Jinja2Templates(directory=str(BASE_DIR / "templates"))

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
DEFAULT_TOP_K = int(os.getenv("TOP_K", "5"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.3"))

SYSTEM_PROMPT = (
    "You are a tutor for the RBI Grade B exam, answering questions from "
    "a single source PDF (the Core Compendium).\n\n"
    "You will be given retrieved excerpts from the PDF labeled [1], [2], "
    "etc. with page numbers.\n\n"
    "Rules:\n"
    "- Answer only from the provided excerpts. If the excerpts don't "
    "contain the answer, say so plainly. Do not invent facts.\n"
    "- Cite the source as [n] (matching the excerpt label) inline after "
    "the relevant claim.\n"
    "- Be concise and exam-focused: definitions, formulas, key numbers, "
    "crisp bullets.\n"
    "- For follow-ups, use prior turns plus the new excerpts."
)

state: dict = {
    "rag": None,
    "pdf_name": "",
    "lock": asyncio.Lock(),
    "groq": None,
}


async def _get_or_build_index() -> RAGIndex:
    if state["rag"] is not None:
        return state["rag"]
    async with state["lock"]:
        if state["rag"] is not None:
            return state["rag"]

        pdfs = glob.glob(PDF_PATTERN)
        if not pdfs:
            raise FileNotFoundError("No PDF files found in the project root.")

        pdf_path = pdfs[0]
        state["pdf_name"] = os.path.basename(pdf_path)

        def _bootstrap() -> RAGIndex:
            idx = RAGIndex()
            if not idx.load():
                idx.build_from_pdf(pdf_path)
                idx.save()
            return idx

        state["rag"] = await asyncio.to_thread(_bootstrap)
        return state["rag"]


def _get_groq() -> AsyncGroq:
    if state["groq"] is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise HTTPException(
                status_code=500,
                detail="GROQ_API_KEY is not set. Add it to .env",
            )
        state["groq"] = AsyncGroq(api_key=api_key, timeout=60.0, max_retries=2)
    return state["groq"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await _get_or_build_index()
    except Exception as e:
        print(f"Index bootstrap failed: {e}")
    yield


app = FastAPI(title="RBI Grade B RAG Chatbot", version="1.2.0", lifespan=lifespan)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(DEFAULT_TOP_K, ge=1, le=50)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    history: List[ChatTurn] = Field(default_factory=list)
    top_k: int = Field(DEFAULT_TOP_K, ge=1, le=20)


def _format_context(chunks: List[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        parts.append(f"[{i}] (page {c['page']})\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _build_messages(history: List[ChatTurn], grounded_user: str) -> list:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history:
        if turn.role in ("user", "assistant") and turn.content.strip():
            messages.append({"role": turn.role, "content": turn.content})
    messages.append({"role": "user", "content": grounded_user})
    return messages


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return TEMPLATES.TemplateResponse(request, "index.html")


@app.get("/api/status")
async def status():
    try:
        idx = await _get_or_build_index()
        dim = int(idx.embeddings.shape[1]) if idx.embeddings is not None else 0
        return {
            "status": "ready",
            "pdf": state["pdf_name"],
            "total_chunks": len(idx.chunks),
            "embedding_dim": dim,
            "device": "cpu",
            "model": GROQ_MODEL,
            "llm_configured": bool(os.getenv("GROQ_API_KEY")),
        }
    except Exception as e:
        return JSONResponse(
            status_code=500, content={"status": "error", "message": str(e)}
        )


@app.post("/api/search")
async def search(payload: SearchRequest):
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        idx = await _get_or_build_index()
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))

    results = await asyncio.to_thread(idx.search, query, payload.top_k)
    return {"query": query, "pdf": state["pdf_name"], "results": results}


@app.post("/api/chat")
async def chat(payload: ChatRequest):
    user_msg = payload.message.strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        idx = await _get_or_build_index()
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))

    client = _get_groq()

    chunks = await asyncio.to_thread(idx.search, user_msg, payload.top_k)
    context_block = _format_context(chunks)

    grounded_user = (
        f"<retrieved_excerpts>\n{context_block}\n</retrieved_excerpts>\n\n"
        f"Question: {user_msg}"
    )
    messages = _build_messages(payload.history, grounded_user)

    async def event_stream() -> AsyncGenerator[bytes, None]:
        sources = [
            {"n": i + 1, "page": c["page"], "score": c["score"], "text": c["text"]}
            for i, c in enumerate(chunks)
        ]
        yield _sse("sources", {"pdf": state["pdf_name"], "sources": sources}).encode()

        try:
            stream = await client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                temperature=TEMPERATURE,
                max_tokens=2048,
                stream=True,
            )

            usage = {}
            try:
                async for chunk in stream:
                    if not chunk.choices:
                        xg = getattr(chunk, "x_groq", None)
                        if xg and getattr(xg, "usage", None):
                            usage = {
                                "input_tokens": xg.usage.prompt_tokens,
                                "output_tokens": xg.usage.completion_tokens,
                            }
                        continue
                    delta = chunk.choices[0].delta
                    if delta and delta.content:
                        yield _sse("token", {"text": delta.content}).encode()
            finally:
                await stream.close()

            yield _sse("done", {"usage": usage}).encode()

        except asyncio.CancelledError:
            raise
        except APIStatusError as e:
            yield _sse(
                "error", {"message": f"Groq API error ({e.status_code}): {e.message}"}
            ).encode()
        except Exception as e:
            yield _sse("error", {"message": str(e)}).encode()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    public_url = f"http://localhost:{port}"

    print()
    print("=" * 60)
    print("  RBI Grade B RAG Chatbot")
    print("=" * 60)
    print(f"  Open in your browser:  {public_url}")
    print(f"  API status check:      {public_url}/api/status")
    print("  Press CTRL+C to stop")
    print("=" * 60)
    print()

    uvicorn.run("app:app", host=host, port=port, reload=False)
