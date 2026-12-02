"""Question answering and bounded, in-memory CSV analysis over HTTP."""

import csv
import io
import json
import logging
import math
import os
import statistics
import time
from typing import Annotated
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from openai import APIError, APITimeoutError, OpenAI, RateLimitError
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

LOGGER = logging.getLogger("qa_service")
MAX_QUESTION_LENGTH = 1200
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1,
                                          max_length=MAX_QUESTION_LENGTH, strict=True)]


class ChatQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Question


class CSVQuestion(ChatQuestion):
    csv_text: str = Field(min_length=1, max_length=16_384, strict=True)


class ChatAnswer(BaseModel):
    question: str
    answer: str


class ColumnStats(BaseModel):
    column: str
    count: int
    missing: int
    minimum: float
    maximum: float
    mean: float


class AnalysisAnswer(ChatAnswer):
    statistics: ColumnStats


class ServiceError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


def invalid_csv(message):
    return ServiceError(422, "INVALID_CSV", message)


def parse_table(text):
    try:
        rows = list(csv.reader(io.StringIO(text, newline=""), strict=True))
    except csv.Error as exc:
        raise invalid_csv("Malformed CSV.") from exc
    if not 2 <= len(rows) <= 201:
        raise invalid_csv("Provide a header and 1 to 200 data rows.")
    headers = [name.strip() for name in rows[0]]
    if not 1 <= len(headers) <= 12 or not all(headers) or len(set(headers)) != len(headers):
        raise invalid_csv("Provide 1 to 12 unique, non-empty column names.")
    if any(len(name) > 64 for name in headers) or any(len(row) != len(headers) for row in rows[1:]):
        raise invalid_csv("Check column name lengths and row widths.")
    return headers, rows[1:]


def summarize_column(headers, rows, column):
    if not isinstance(column, str) or column not in headers:
        raise ServiceError(502, "INVALID_TOOL_CALL", "The model selected an unknown column.")
    index = headers.index(column)
    values = []
    for row in rows:
        cell = row[index].strip()
        if not cell:
            continue
        try:
            number = float(cell)
        except ValueError as exc:
            raise invalid_csv("The selected column contains non-numeric data.") from exc
        if not math.isfinite(number) or abs(number) > 1e100:
            raise invalid_csv("Numeric values must be finite and at most 1e100 in magnitude.")
        values.append(number)
    if not values:
        raise invalid_csv("The selected column has no numeric observations.")
    return ColumnStats(column=column, count=len(values), missing=len(rows) - len(values),
                       minimum=min(values), maximum=max(values), mean=statistics.fmean(values))


def call_model(client, **payload):
    try:
        response = client.chat.completions.create(**payload)
    except APITimeoutError as exc:
        raise ServiceError(504, "MODEL_TIMEOUT", "The model timed out.") from exc
    except RateLimitError as exc:
        raise ServiceError(503, "MODEL_RATE_LIMITED", "The model is busy.") from exc
    except json.JSONDecodeError as exc:
        raise ServiceError(502, "INVALID_MODEL_RESPONSE", "Invalid upstream response.") from exc
    except APIError as exc:
        raise ServiceError(502, "MODEL_UNAVAILABLE", "The model is unavailable.") from exc
    choices = getattr(response, "choices", None)
    message = getattr(choices[0], "message", None) if isinstance(choices, list) and choices else None
    if message is None:
        raise ServiceError(502, "EMPTY_MODEL_RESPONSE", "The model returned no message.")
    return message


def answer_text(message):
    content = getattr(message, "content", None)
    if not isinstance(content, str) or not content.strip():
        raise ServiceError(502, "EMPTY_MODEL_RESPONSE", "The model returned no answer.")
    return content.strip()


def analyze(client, model, request):
    headers, rows = parse_table(request.csv_text)
    function = {"name": "summarize_column", "description": "Compute count, missing, minimum, maximum and mean.",
                "parameters": {"type": "object", "properties": {"column": {"type": "string", "enum": headers}},
                               "required": ["column"], "additionalProperties": False}}
    messages = [
        {"role": "system", "content": "Select exactly one CSV column using the supplied function."},
        {"role": "user", "content": request.question},
    ]
    message = call_model(client, model=model, messages=messages,
                         tools=[{"type": "function", "function": function}],
                         tool_choice={"type": "function", "function": {"name": "summarize_column"}})
    calls = getattr(message, "tool_calls", None) or []
    if len(calls) != 1:
        raise ServiceError(502, "INVALID_TOOL_CALL", "Expected exactly one function call.")
    call = calls[0]
    fn = getattr(call, "function", None)
    if not call.id or fn is None or fn.name != "summarize_column":
        raise ServiceError(502, "INVALID_TOOL_CALL", "Unexpected function call.")
    try:
        arguments = json.loads(fn.arguments)
    except (TypeError, ValueError) as exc:
        raise ServiceError(502, "INVALID_TOOL_CALL", "Malformed function arguments.") from exc
    if not isinstance(arguments, dict) or set(arguments) != {"column"}:
        raise ServiceError(502, "INVALID_TOOL_CALL", "Unexpected function arguments.")
    stats = summarize_column(headers, rows, arguments["column"])
    assistant_turn = {"role": "assistant", "content": message.content,
                      "tool_calls": [call.model_dump(exclude_none=True)]}
    # Some reasoning models require this provider-specific field on subsequent tool turns.
    reasoning = getattr(message, "reasoning_content", None)
    if isinstance(reasoning, str):
        assistant_turn["reasoning_content"] = reasoning
    messages.extend([assistant_turn, {"role": "tool", "tool_call_id": call.id, "content": stats.model_dump_json()}])
    final = call_model(client, model=model, messages=messages)
    return AnalysisAnswer(question=request.question, answer=answer_text(final), statistics=stats)


def create_app(client: OpenAI, model: str) -> FastAPI:
    app = FastAPI(title="DeepSeek QA Service")

    @app.middleware("http")
    async def record_request(request: Request, call_next):
        request_id = uuid4().hex
        start = time.monotonic()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        route = request.scope.get("route")
        LOGGER.info("request_id=%s route=%s status=%d elapsed_ms=%.1f", request_id,
                    getattr(route, "path", "unmatched"), response.status_code, (time.monotonic() - start) * 1000)
        return response

    @app.exception_handler(ServiceError)
    async def service_error(_: Request, exc: ServiceError):
        return JSONResponse({"code": exc.code, "message": exc.message}, status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, __: RequestValidationError):
        return JSONResponse({"code": "INVALID_REQUEST", "message": "Check the required fields and lengths."}, status_code=422)

    @app.get("/")
    def home():
        return {"message": "ready"}

    @app.post("/chat", response_model=ChatAnswer)
    def chat(request: ChatQuestion):
        messages = [{"role": "system", "content": "Answer the question in plain text."},
                    {"role": "user", "content": request.question}]
        return ChatAnswer(question=request.question, answer=answer_text(call_model(client, model=model, messages=messages)))

    @app.post("/analyze", response_model=AnalysisAnswer)
    def analyze_request(request: CSVQuestion):
        return analyze(client, model, request)

    return app


def provider_client(key, transport=None):
    return OpenAI(api_key=key, base_url="https://api.deepseek.com", timeout=15.0,
                  max_retries=1, http_client=transport)


if __name__ == "__main__":
    key = os.getenv("DEEPSEEK_API_KEY")
    model = os.getenv("DEEPSEEK_MODEL")
    if not key or not model:
        raise SystemExit("Set DEEPSEEK_API_KEY and DEEPSEEK_MODEL.")
    logging.basicConfig(level=logging.INFO)
    with provider_client(key) as provider:
        uvicorn.run(create_app(provider, model), host=os.getenv("BIND_HOST", "127.0.0.1"), port=8000)
