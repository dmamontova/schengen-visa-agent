"""HTTP sessions and explicit confirmation of a visa preparation plan."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import secrets
import sqlite3
from contextlib import closing, contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from typing import Annotated, Protocol
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import Field

from .agent import VisaAgent
from .config import Settings
from .data import DataUnavailable, LocalData
from .providers import Provider, make_provider
from .schemas import CITY_NAMES, City, Country, StrictArguments, VisaRequirementsArgs, VisaStatisticsArgs
from .tools import FaultInjector, ToolExecutor


LOGGER = logging.getLogger(__name__)
IdempotencyKey = Annotated[str | None, Header(alias="Idempotency-Key", min_length=1, max_length=128)]


def request_fingerprint(body: StrictArguments) -> str:
    payload = json.dumps(body.model_dump(), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


class ProviderFactory(Protocol):
    def __call__(
        self, provider: str, model: str, timeout_sec: float, *, max_tokens: int,
    ) -> Provider: ...


class Question(StrictArguments):
    text: str = Field(min_length=1, max_length=4000)


class PlanRequest(StrictArguments):
    country: Country
    city: City


class PlanMessage(StrictArguments):
    plan: PlanRequest


class Confirmation(StrictArguments):
    action_id: str = Field(min_length=1, max_length=64)
    approved: bool


class SessionStore:
    def __init__(self, path: Path):
        self.path = path
        self.lock = Lock()
        self.active_sessions: set[str] = set()
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 0,
                    state TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS idempotent_responses (
                    owner TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    request_key TEXT NOT NULL,
                    request_hash TEXT NOT NULL,
                    response TEXT NOT NULL,
                    PRIMARY KEY (owner, scope, request_key)
                );
            """)

    @contextmanager
    def one_mutation_at_a_time(self, session_id: str):
        with self.lock:
            if session_id in self.active_sessions:
                raise HTTPException(409, "В этой сессии уже выполняется запрос.")
            self.active_sessions.add(session_id)
        try:
            yield
        finally:
            with self.lock:
                self.active_sessions.remove(session_id)

    @staticmethod
    def _replay(db, owner: str, scope: str, key: str | None, fingerprint: str) -> dict | None:
        if key is None:
            return None
        row = db.execute(
            """SELECT request_hash, response FROM idempotent_responses
               WHERE owner = ? AND scope = ? AND request_key = ?""",
            (owner, scope, key),
        ).fetchone()
        if row is None:
            return None
        if row[0] != fingerprint:
            raise HTTPException(409, "Ключ идемпотентности уже использован для другого запроса.")
        return json.loads(row[1])

    @staticmethod
    def _remember(db, owner: str, scope: str, key: str | None, fingerprint: str, response: dict):
        if key is not None:
            db.execute(
                "INSERT INTO idempotent_responses VALUES (?, ?, ?, ?, ?)",
                (owner, scope, key, fingerprint, json.dumps(response, ensure_ascii=False)),
            )

    def replay(self, owner: str, scope: str, key: str | None, fingerprint: str) -> dict | None:
        with closing(sqlite3.connect(self.path)) as db:
            return self._replay(db, owner, scope, key, fingerprint)

    def create(self, owner: str, key: str | None) -> dict:
        state = {"history": [], "pending_action": None, "saved_plans": []}
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            replay = self._replay(db, owner, "sessions", key, "")
            if replay is not None:
                return replay
            session_id = uuid4().hex
            db.execute(
                "INSERT INTO sessions (id, owner, state) VALUES (?, ?, ?)",
                (session_id, owner, json.dumps(state)),
            )
            response = {"session_id": session_id}
            self._remember(db, owner, "sessions", key, "", response)
            return response

    def load(self, session_id: str, owner: str) -> tuple[dict, int]:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                "SELECT state, version FROM sessions WHERE id = ? AND owner = ?",
                (session_id, owner),
            ).fetchone()
        if row is None:
            raise HTTPException(404, "Диалог не найден")
        return json.loads(row[0]), row[1]

    def save(
        self, session_id: str, owner: str, state: dict, version: int,
        *, scope: str, key: str | None, fingerprint: str, response: dict,
    ) -> dict:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            replay = self._replay(db, owner, scope, key, fingerprint)
            if replay is not None:
                return replay
            updated = db.execute(
                """UPDATE sessions SET state = ?, version = version + 1
                   WHERE id = ? AND owner = ? AND version = ?""",
                (json.dumps(state, ensure_ascii=False), session_id, owner, version),
            )
            if updated.rowcount != 1:
                raise HTTPException(409, "Состояние диалога изменилось. Обновите его.")
            self._remember(db, owner, scope, key, fingerprint, response)
            return response


def prepare_plan(data: LocalData, selection: PlanRequest, state: dict) -> dict:
    now = datetime.now(timezone.utc)
    pending = state["pending_action"]
    if pending and datetime.fromisoformat(pending["expires_at"]) > now:
        raise HTTPException(409, "Сначала подтвердите или отмените текущий план")
    requirements = data.get_visa_requirements(
        VisaRequirementsArgs(country=selection.country, city=selection.city)
    )
    action = {
        "id": uuid4().hex,
        "expires_at": (now + timedelta(minutes=15)).isoformat(),
        "plan": {
            **selection.model_dump(),
            "title": "Подготовка документов для туристической визы",
            "steps": [
                "Проверить актуальные требования на официальном портале.",
                "Заполнить анкету и собрать документы по актуальному списку.",
                "Проверить порядок подачи и доступные даты записи.",
            ],
            "official_portal": requirements["official_portal"],
        },
    }
    state["pending_action"] = action
    return {"status": "needs_confirmation", "action": action}


def create_app(*, provider_factory: ProviderFactory | None = None) -> FastAPI:
    settings = Settings.from_env()
    # Tokens are provisioned by the service operator. The mapping is server-side.
    tokens = json.loads(os.getenv("AGENT_SESSION_TOKENS", "{}"))
    if (
        not isinstance(tokens, dict)
        or not tokens
        or any(
            not token or not token.isascii() or not isinstance(owner, str) or not owner.strip()
            for token, owner in tokens.items()
        )
    ):
        raise ValueError("Set AGENT_SESSION_TOKENS to a JSON object mapping tokens to user IDs")

    store = SessionStore(Path(os.getenv("AGENT_SESSION_DB", "sessions.sqlite3")))
    # Evaluation-only configuration. Ordinary HTTP responses never expose
    # evidence or test-only clock overrides.
    eval_mode = os.getenv("AGENT_EVAL_MODE") == "1"
    eval_as_of = date.fromisoformat(os.environ["AGENT_EVAL_AS_OF"]) if eval_mode and os.getenv("AGENT_EVAL_AS_OF") else None
    eval_cases = os.getenv("AGENT_EVAL_CASES_FILE", "cases.json") if eval_mode else "cases.json"
    data = LocalData(settings.data_dir, as_of=eval_as_of, cases_file=eval_cases)
    bearer = HTTPBearer(auto_error=False)
    app = FastAPI(title="Schengen Visa Agent")

    demo_tool_timeout = os.getenv("AGENT_DEMO_TOOL_TIMEOUT") == "1"
    if demo_tool_timeout and settings.provider != "mock":
        raise ValueError("AGENT_DEMO_TOOL_TIMEOUT requires the mock provider")

    @app.middleware("http")
    async def identify_request(request: Request, call_next):
        request.state.request_id = uuid4().hex
        try:
            response = await call_next(request)
        except Exception as exc:
            LOGGER.error("Request %s failed: %s", request.state.request_id, type(exc).__name__)
            response = JSONResponse(
                {"status": "error", "error": {"code": "internal_error", "message": "Сервис недоступен."},
                 "request_id": request.state.request_id},
                status_code=500,
            )
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.exception_handler(HTTPException)
    async def handle_http_error(request: Request, error: HTTPException):
        code = {
            401: "unauthorized", 404: "not_found", 409: "conflict",
            422: "context_limit", 429: "step_limit", 503: "model_unavailable", 504: "request_timeout",
        }.get(error.status_code, "request_failed")
        return JSONResponse(
            {"status": "error", "error": {"code": code, "message": error.detail},
             "request_id": request.state.request_id},
            status_code=error.status_code,
            headers=error.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation(request: Request, error: RequestValidationError):
        return JSONResponse(
            {"status": "error", "error": {"code": "validation", "message": "Проверьте поля запроса.",
             "fields": [list(item["loc"]) for item in error.errors()]},
             "request_id": request.state.request_id},
            status_code=422,
        )

    def current_user(
        credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    ) -> str:
        if credentials and credentials.credentials.isascii():
            for token, owner in tokens.items():
                if secrets.compare_digest(credentials.credentials, token):
                    return owner
        raise HTTPException(401, "Требуется действующий токен", headers={"WWW-Authenticate": "Bearer"})

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard_page():
        return HTMLResponse(
            (Path(__file__).parent / "web" / "index.html").read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                     "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY",
                     "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"},
        )

    @app.get("/dashboard")
    def dashboard(
        period_days: Annotated[int, Field(ge=30, le=365)] = 365,
        city: City | None = None,
        owner: str = Depends(current_user),
    ):
        # Same data and statistical rules as the agent; no LLM or state writes.
        today = data.as_of or date.today()
        rows = data._load(data.cases_file)
        countries = []
        for country in ("france", "italy", "spain"):
            matching = [r for r in rows if r["country"] == country]
            try:
                stats = data.get_visa_statistics(VisaStatisticsArgs(
                    country=country, city=city, period_days=period_days,
                ))
            except DataUnavailable:
                stats = None
            requirements = data.get_visa_requirements(VisaRequirementsArgs(country=country))
            countries.append({
                "country": country,
                "total_cases": len(matching),
                "statistics": stats,
                "official_portal": requirements["official_portal"],
            })
        return {
            "as_of": today.isoformat(),
            "from_date": (today - timedelta(days=period_days)).isoformat(),
            "period_days": period_days,
            "city": city,
            "cities": CITY_NAMES,
            "total_cases": len(rows),
            "source_types": sorted({r["source_type"] for r in rows}),
            "countries": countries,
            "provider": settings.provider,
            "model": settings.model,
        }

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/sessions", status_code=201)
    def create_session(owner: str = Depends(current_user), key: IdempotencyKey = None):
        return store.create(owner, key)

    @app.get("/sessions/{session_id}")
    def get_session(session_id: str, owner: str = Depends(current_user)):
        state, _ = store.load(session_id, owner)
        return {"session_id": session_id, **state}

    def run_question(question: str, history: list[dict]):
        faults = FaultInjector({"search_visa_cases": ["timeout", "timeout"]}) if demo_tool_timeout else None
        provider = (provider_factory or make_provider)(
            settings.provider, settings.model, min(settings.timeout_sec, settings.request_timeout_sec),
            max_tokens=settings.max_output_tokens,
        )
        executor = ToolExecutor(data, faults)
        agent = VisaAgent(provider, executor, settings.max_steps)
        result = agent.run(
            question, history=history[-12:], max_context_bytes=settings.max_context_bytes,
            timeout_sec=settings.request_timeout_sec,
        )
        # In evaluation mode the runner needs the factual evidence seen by the
        # model. Pass only known structured fields; never pass case free-text.
        evidence = {}
        if eval_mode:
            for name, tool_result in executor.successful_results.items():
                safe = {key: value for key, value in tool_result.items()
                        if key not in {"cases", "summary", "hint"}}
                if name == "search_visa_cases":
                    safe["cases"] = [
                        {key: value for key, value in case.items()
                         if key not in {"summary", "source_url"}}
                        for case in tool_result.get("cases", [])
                    ]
                evidence[name] = safe
        return result, evidence, getattr(provider, "token_usage", None)

    @app.post("/sessions/{session_id}/messages")
    async def send_message(
        session_id: str, message: Question | PlanMessage,
        owner: str = Depends(current_user), key: IdempotencyKey = None,
    ):
        scope = f"{session_id}/messages"
        fingerprint = request_fingerprint(message)
        # Check ownership before attempting to acquire the session lock.
        store.load(session_id, owner)
        with store.one_mutation_at_a_time(session_id):
            state, version = store.load(session_id, owner)
            replay = store.replay(owner, scope, key, fingerprint)
            if replay is not None:
                return replay
            if isinstance(message, PlanMessage):
                response = prepare_plan(data, message.plan, state)
            else:
                history = state["history"]
                try:
                    result, evidence, token_usage = await asyncio.wait_for(
                        asyncio.to_thread(run_question, message.text, history),
                        timeout=settings.request_timeout_sec,
                    )
                except asyncio.TimeoutError:
                    raise HTTPException(504, "Превышено время ожидания. Попробуйте позже.") from None
                except Exception as exc:
                    LOGGER.error("Model setup failed: %s", type(exc).__name__)
                    raise HTTPException(503, "Модель временно недоступна. Попробуйте позже.") from None
                if result.error_code == "model_unavailable":
                    raise HTTPException(503, "Модель временно недоступна. Попробуйте позже.")
                if result.error_code == "request_timeout":
                    raise HTTPException(504, result.answer)
                if result.error_code == "context_limit":
                    raise HTTPException(422, result.answer)
                if result.error_code == "step_limit":
                    raise HTTPException(429, result.answer)
                history.extend([
                    {"role": "user", "content": message.text},
                    {"role": "assistant", "content": result.answer},
                ])
                response = {"status": "answer", "text": result.answer, "trace": result.trace}
                if eval_mode:
                    response["_eval"] = {
                        "evidence": evidence,
                        "steps": result.steps,
                        "token_usage": token_usage,
                    }
            return store.save(
                session_id, owner, state, version, scope=scope, key=key,
                fingerprint=fingerprint, response=response,
            )

    @app.post("/sessions/{session_id}/confirm")
    def confirm(
        session_id: str, decision: Confirmation, owner: str = Depends(current_user),
        key: IdempotencyKey = None,
    ):
        scope = f"{session_id}/confirm"
        fingerprint = request_fingerprint(decision)
        store.load(session_id, owner)
        with store.one_mutation_at_a_time(session_id):
            state, version = store.load(session_id, owner)
            replay = store.replay(owner, scope, key, fingerprint)
            if replay is not None:
                return replay
            pending = state["pending_action"]
            if (
                pending is None
                or pending["id"] != decision.action_id
                or datetime.fromisoformat(pending["expires_at"]) <= datetime.now(timezone.utc)
            ):
                raise HTTPException(409, "Карточка подтверждения недействительна или устарела")
            state["pending_action"] = None
            if decision.approved:
                state["saved_plans"].append(pending["plan"])
                response = {"status": "saved", "plan": pending["plan"]}
            else:
                response = {"status": "cancelled"}
            return store.save(
                session_id, owner, state, version, scope=scope, key=key,
                fingerprint=fingerprint, response=response,
            )

    return app
