import asyncio
import hashlib
import hmac
import io
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from filelock import Timeout
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

import access
import jobs
import storage
from settings import settings
from workflow import Summary

MAX_BYTES = 12 * 1024 * 1024
DATASET = "hmnshudhmn24/noisy-medical-document-images-ocr"


@asynccontextmanager
async def lifespan(app):
    jobs.initialize()
    stop = threading.Event()
    threads = [
        threading.Thread(target=jobs.worker, args=(stop,), daemon=True)
        for _ in range(settings.extraction_workers)
    ]
    for thread in threads:
        thread.start()
    app.state.agents = asyncio.Semaphore(4)
    app.state.downloads = asyncio.Semaphore(4)
    async with httpx.AsyncClient(trust_env=False, timeout=240) as client:
        app.state.client = client
        try:
            yield
        finally:
            stop.set()
            jobs.wake.set()
            for thread in threads:
                await asyncio.to_thread(thread.join, 2)


app = FastAPI(
    title="Discharge desk",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


class Gate:
    """Authenticate and bound input before multipart parsing or disk spooling."""

    def __init__(self, app):
        self.app = app
        self.calls = defaultdict(deque)
        self.slots = asyncio.Semaphore(16)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        user = access.authenticate(headers.get(b"authorization", b"").decode("latin1"))

        async def reject(status, message):
            await JSONResponse({"detail": message}, status)(scope, receive, send)

        if not user:
            return await reject(401, "Sign in with a valid access key.")
        scope.setdefault("state", {})["user"] = user
        writing = scope["method"] == "POST"
        calls = self.calls[user.name, writing]
        now = time.monotonic()
        while calls and calls[0] < now - 60:
            calls.popleft()
        if len(calls) >= (30 if writing else 360):
            return await reject(429, "Rate limit reached. Retry in a minute.")
        calls.append(now)

        async def secure_send(message):
            if message["type"] == "http.response.start":
                message["headers"].extend(
                    [
                        (b"cache-control", b"no-store"),
                        (b"x-content-type-options", b"nosniff"),
                        (b"x-frame-options", b"DENY"),
                    ]
                )
            await send(message)

        if not writing:
            return await self.app(scope, receive, secure_send)
        limit = MAX_BYTES + 65536 if scope["path"] == "/documents" else 128 * 1024
        size = headers.get(b"content-length", b"")
        if size and (not size.isdigit() or len(size) > 9 or int(size) > limit):
            return await reject(413, "Request too large")
        if self.slots.locked():
            return await reject(429, "Server busy. Retry shortly.")
        async with self.slots:
            chunks = bytearray()
            try:
                async with asyncio.timeout(30):
                    while True:
                        part = await receive()
                        if part["type"] == "http.disconnect":
                            return
                        if len(chunks) + len(part["body"]) > limit:
                            return await reject(413, "Request too large")
                        chunks.extend(part["body"])
                        if not part.get("more_body", False):
                            break
            except TimeoutError:
                return await reject(408, "Request timed out")

            async def buffered():
                return {
                    "type": "http.request",
                    "body": bytes(chunks),
                    "more_body": False,
                }

            await self.app(scope, buffered, secure_send)


app.add_middleware(Gate)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
)


@app.exception_handler(RequestValidationError)
def invalid(request, error):
    return JSONResponse(
        {"detail": "Invalid request. Check field values and dates."}, 422
    )


@app.exception_handler(FileNotFoundError)
def missing(request, error):
    return JSONResponse({"detail": "Record not found"}, 404)


@app.exception_handler(jobs.Busy)
def busy(request, error):
    return JSONResponse({"detail": "Queue full. Try again later."}, 429)


@app.exception_handler(Timeout)
@app.exception_handler(jobs.Conflict)
def conflict(request, error):
    return JSONResponse(
        {"detail": "Record changed or busy. Reload before continuing."}, 409
    )


@app.exception_handler(SQLAlchemyError)
def database_error(request, error):
    return JSONResponse({"detail": "Database unavailable. Retry approval."}, 503)


@app.exception_handler(httpx.HTTPError)
def upstream_error(request, error):
    return JSONResponse({"detail": "Upstream service unavailable."}, 502)


def status(user, key):
    row = jobs.get(user, key)
    payload = {"document_id": key, "status": row["status"], "revision": row["revision"]}
    if row["status"] in ("ready", "approved"):
        payload.update(storage.load(key))
    return payload


async def submit(request, raw, source, retry_key=None):
    if not retry_key:
        if len(raw) > MAX_BYTES:
            raise HTTPException(413, "12 MiB limit")
        try:
            with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG"]) as image:
                if image.width * image.height > 20_000_000 or min(image.size) < 64:
                    raise ValueError
        except (
            UnidentifiedImageError,
            ValueError,
            Image.DecompressionBombError,
            SyntaxError,
            OSError,
        ) as exc:
            raise HTTPException(
                422, "Use a readable JPEG or PNG up to 20 megapixels."
            ) from exc
    user = request.state.user
    key = await run_in_threadpool(jobs.enqueue, user, raw, source, retry_key)
    result = await run_in_threadpool(status, user, key)
    if result["status"] == "queued":
        return JSONResponse(
            result, 202, headers={"Location": "/documents/" + key, "Retry-After": "3"}
        )
    return result


@app.post("/documents")
async def upload(request: Request, file: UploadFile):
    return await submit(request, await file.read(MAX_BYTES + 1), "upload")


@app.post("/samples/{number}")
async def sample(request: Request, number: int):
    if not 1 <= number <= 500:
        raise HTTPException(422, "Choose 1–500")
    name = f"med_doc_discharge_summary_{200000 + number}_noisy.jpg"
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/main/discharge_summaries/{name}"
    if app.state.downloads.locked():
        raise jobs.Busy
    async with (
        app.state.downloads,
        app.state.client.stream(
            "GET", url, timeout=60, follow_redirects=True
        ) as response,
    ):
        response.raise_for_status()
        raw = bytearray()
        async for chunk in response.aiter_bytes(65536):
            if len(raw) + len(chunk) > MAX_BYTES:
                raise HTTPException(413, "Sample too large")
            raw.extend(chunk)
    return await submit(request, bytes(raw), name)


@app.get("/session")
async def session(request: Request):
    return {"admin": request.state.user.admin}


@app.get("/documents")
def documents(request: Request, limit: int = 50, offset: int = 0):
    if not 1 <= limit <= 100 or offset < 0 or offset > 10000000:
        raise HTTPException(422, "Invalid page")
    return jobs.listing(request.state.user, limit, offset)


@app.get("/documents/{key}")
def document(request: Request, key: str):
    return status(request.state.user, key)


@app.get("/documents/{key}/image")
def original(request: Request, key: str):
    jobs.get(request.state.user, key)
    raw = (storage.folder(key) / "original").read_bytes()
    return Response(
        raw, media_type="image/png" if raw.startswith(b"\x89PNG") else "image/jpeg"
    )


@app.post("/documents/{key}/retry")
async def retry(request: Request, key: str):
    return await submit(request, None, None, key)


class Review(BaseModel):
    verified_discharge: Literal[True]
    summary: Summary
    revision: int = Field(default=1, ge=1)


@app.post("/documents/{key}/approve")
def approve(request: Request, key: str, review: Review):
    try:
        return jobs.approve(request.state.user, key, review.summary, review.revision)
    except ValueError as error:
        raise HTTPException(409, str(error)) from error


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    conversation_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{1,128}$")


@app.post("/ask/{target}")
async def ask(
    request: Request, target: Literal["records", "medguide"], query: Question
):
    user = request.state.user
    if target == "records" and not user.admin:
        raise HTTPException(403, "Cross-record queries require administrator access.")
    if app.state.agents.locked():
        raise jobs.Busy
    async with app.state.agents:
        headers = {}
        if target == "records":
            url = settings.sql_agent_url.rstrip("/") + "/v1/query"
            headers["Authorization"] = "Bearer " + access.SERVICE.read_text().strip()
            body = {"question": query.question}
        else:
            url = settings.medguide_url.rstrip("/") + "/api/chat"
            body = {"message": query.question, "history": []}
            if settings.medguide_token:
                headers["Authorization"] = "Bearer " + settings.medguide_token
            import secrets

            thread = query.conversation_id or secrets.token_hex(16)
            headers["X-Conversation-ID"] = hmac.new(
                access.SERVICE.read_bytes(),
                f"{user.name}:{thread}".encode(),
                hashlib.sha256,
            ).hexdigest()
        response = await app.state.client.post(url, json=body, headers=headers)
        response.raise_for_status()
        result = response.json()
        if target == "medguide":
            result["conversation_id"] = thread
        return result
