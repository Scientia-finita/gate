# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Unified multi-tenant FastAPI platform service with RFC 9457 Problem Details,
tenant-isolated experiments, stateless MCP v2, and ``@finitum-gate[bot]`` webhooks.
"""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable
from http import HTTPStatus
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from finitum_platform.github_app.config import GitHubAppSettings
from finitum_platform.github_app.manifest import create_manifest_setup_router
from finitum_platform.github_app.router import create_github_webhook_router
from finitum_platform.mcp_server import (
    BuckinghamPiArgs,
    PrecisionAuditArgs,
    PromotionGateArgs,
    StatelessMcpServer,
    SurrogateEvalArgs,
    execute_buckingham_pi,
    execute_certified_surrogate,
    execute_precision_audit,
    execute_promotion_gate,
)
from finitum_platform.rls import (
    TenantIsolatedStore,
    TenantIsolationError,
    TokenBucketLimiter,
    normalize_tenant_id,
)

if TYPE_CHECKING:
    from pathlib import Path

    import httpx


class PlatformProblemError(Exception):
    """Structured exception rendered as RFC 9457 ``application/problem+json``."""

    def __init__(
        self,
        *,
        status: int,
        title: str,
        detail: str,
        problem_type: str = "about:blank",
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(detail)
        self.status = status
        self.title = title
        self.detail = detail
        self.problem_type = problem_type
        self.headers = headers


class CreateExperimentRequest(BaseModel):
    """Payload for ``POST /v1/experiments``."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=128)
    lost: int = Field(ge=0)
    gained: int = Field(ge=0)
    total: int = Field(ge=1)
    max_allowed_loss: float = Field(default=0.02, ge=0.0, lt=1.0)
    invariant_failures: int = Field(default=0, ge=0)


def build_problem_json(
    *,
    status: int,
    title: str,
    detail: str,
    instance: str,
    problem_type: str = "about:blank",
    extras: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Construct an RFC 9457 ``application/problem+json`` response."""
    body: dict[str, Any] = {
        "type": problem_type,
        "title": title,
        "status": status,
        "detail": detail,
        "instance": instance,
    }
    if extras:
        body.update(extras)
    return JSONResponse(
        status_code=status,
        media_type="application/problem+json",
        content=body,
        headers=headers,
    )


def _http_status_phrase(status_code: int) -> str:
    try:
        return HTTPStatus(status_code).phrase
    except ValueError:
        return "HTTP Error"


def _extract_client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For", "").strip()
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client is not None and request.client.host:
        return request.client.host
    return "127.0.0.1"


def _require_tenant_id(request: Request) -> str:
    raw = request.headers.get("X-Tenant-ID")
    if raw is None or not raw.strip():
        raise PlatformProblemError(
            status=401,
            title="Missing Tenant Context",
            detail="Header 'X-Tenant-ID' containing a valid tenant UUID is required.",
            problem_type="https://finitum.dev/problems/missing-tenant",
        )
    try:
        return normalize_tenant_id(raw)
    except TenantIsolationError as exc:
        raise PlatformProblemError(
            status=400,
            title="Malformed Tenant Identifier",
            detail=str(exc),
            problem_type="https://finitum.dev/problems/invalid-tenant",
        ) from exc


async def _handle_platform_problem(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, PlatformProblemError)
    return build_problem_json(
        status=exc.status,
        title=exc.title,
        detail=exc.detail,
        instance=request.url.path,
        problem_type=exc.problem_type,
        headers=exc.headers,
    )


async def _handle_validation_problem(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    sanitized_errors = [
        {
            "loc": [str(part) for part in err.get("loc", ())],
            "msg": str(err.get("msg", "Invalid value")),
            "type": str(err.get("type", "value_error")),
        }
        for err in exc.errors()
    ]
    return build_problem_json(
        status=422,
        title="Unprocessable Request Payload",
        detail=f"{len(sanitized_errors)} validation error(s) in request.",
        instance=request.url.path,
        problem_type="https://finitum.dev/problems/validation-error",
        extras={"errors": sanitized_errors},
    )


async def _handle_http_problem(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    return build_problem_json(
        status=exc.status_code,
        title=_http_status_phrase(exc.status_code),
        detail=str(exc.detail),
        instance=request.url.path,
    )


async def _handle_tenant_problem(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, TenantIsolationError)
    return build_problem_json(
        status=403,
        title="Tenant Isolation Violation",
        detail=str(exc),
        instance=request.url.path,
        problem_type="https://finitum.dev/problems/tenant-isolation",
    )


async def _handle_domain_value_problem(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ValueError)
    return build_problem_json(
        status=422,
        title="Domain Constraint Violation",
        detail=str(exc),
        instance=request.url.path,
        problem_type="https://finitum.dev/problems/domain-constraint",
    )


def _register_problem_handlers(app: FastAPI) -> None:
    app.add_exception_handler(PlatformProblemError, _handle_platform_problem)
    app.add_exception_handler(RequestValidationError, _handle_validation_problem)
    app.add_exception_handler(StarletteHTTPException, _handle_http_problem)
    app.add_exception_handler(TenantIsolationError, _handle_tenant_problem)
    app.add_exception_handler(ValueError, _handle_domain_value_problem)


def _register_rate_limit_middleware(app: FastAPI, limiter: TokenBucketLimiter) -> None:
    @app.middleware("http")
    async def enforce_rate_limit(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if request.url.path == "/healthz":
            return await call_next(request)
        decision = limiter.allow(
            _extract_client_ip(request),
            tenant_id=request.headers.get("X-Tenant-ID"),
        )
        if not decision.allowed:
            retry_secs = max(1, math.ceil(decision.retry_after_seconds))
            return build_problem_json(
                status=429,
                title="Too Many Requests",
                detail=f"Rate limit exceeded for bucket {decision.bucket_key}.",
                instance=request.url.path,
                problem_type="https://finitum.dev/problems/rate-limit",
                headers={"Retry-After": str(retry_secs)},
            )
        return await call_next(request)


def _build_science_router(mcp_server: StatelessMcpServer) -> APIRouter:
    router = APIRouter(tags=["epistemic-science"])

    @router.post("/v1/precision/audit")
    async def precision_audit(body: PrecisionAuditArgs) -> dict[str, Any]:
        return execute_precision_audit(body)

    @router.post("/v1/units/pi-groups")
    async def derive_pi_groups(body: BuckinghamPiArgs) -> dict[str, Any]:
        return execute_buckingham_pi(body)

    @router.post("/v1/gate/decide")
    async def promotion_gate(body: PromotionGateArgs) -> dict[str, Any]:
        return execute_promotion_gate(body)

    @router.post("/v1/surrogate/predict")
    async def surrogate_predict(body: SurrogateEvalArgs) -> dict[str, Any]:
        return execute_certified_surrogate(body, mcp_server.predictor)

    @router.post("/mcp")
    async def mcp_jsonrpc(request: Request) -> Response:
        raw_body = await request.body()
        rpc_reply = mcp_server.handle_json_bytes(raw_body)
        if rpc_reply is None:
            return Response(status_code=202)
        return JSONResponse(status_code=200, content=rpc_reply)

    return router


def _build_experiments_router(store: TenantIsolatedStore) -> APIRouter:
    router = APIRouter(prefix="/v1/experiments", tags=["tenant-experiments"])

    @router.post("", status_code=201)
    async def create_experiment(
        request: Request,
        body: CreateExperimentRequest,
    ) -> dict[str, Any]:
        tenant_id = _require_tenant_id(request)
        record = store.create_experiment(
            tenant_id,
            name=body.name,
            lost=body.lost,
            gained=body.gained,
            total=body.total,
            max_allowed_loss=body.max_allowed_loss,
            invariant_failures=body.invariant_failures,
        )
        return record.to_dict()

    @router.get("")
    async def list_experiments(request: Request) -> dict[str, Any]:
        tenant_id = _require_tenant_id(request)
        items = [rec.to_dict() for rec in store.list_experiments(tenant_id)]
        return {"experiments": items, "count": len(items)}

    @router.get("/{experiment_id}")
    async def get_experiment(request: Request, experiment_id: str) -> dict[str, Any]:
        tenant_id = _require_tenant_id(request)
        rec = store.get_experiment(tenant_id, experiment_id)
        if rec is None:
            raise PlatformProblemError(
                status=404,
                title="Experiment Not Found",
                detail=f"Experiment {experiment_id!r} was not found in active tenant scope.",
                problem_type="https://finitum.dev/problems/not-found",
            )
        return rec.to_dict()

    @router.delete("/{experiment_id}", status_code=204)
    async def delete_experiment(request: Request, experiment_id: str) -> Response:
        tenant_id = _require_tenant_id(request)
        deleted = store.delete_experiment(tenant_id, experiment_id)
        if not deleted:
            raise PlatformProblemError(
                status=404,
                title="Experiment Not Found",
                detail=f"Experiment {experiment_id!r} was not found in active tenant scope.",
                problem_type="https://finitum.dev/problems/not-found",
            )
        return Response(status_code=204)

    return router


def create_platform_app(
    *,
    store: TenantIsolatedStore | None = None,
    rate_limiter: TokenBucketLimiter | None = None,
    mcp_server: StatelessMcpServer | None = None,
    github_settings: GitHubAppSettings | None = None,
    github_http_transport: httpx.AsyncBaseTransport | None = None,
    manifest_env_output_path: Path | None = None,
) -> FastAPI:
    """Create the unified FINITUM multi-tenant FastAPI platform service."""
    exp_store = store or TenantIsolatedStore()
    limiter = rate_limiter or TokenBucketLimiter(capacity=200.0, refill_per_second=50.0)
    mcp = mcp_server or StatelessMcpServer()
    gh_cfg = github_settings or GitHubAppSettings.from_env()

    app = FastAPI(
        title="FINITUM Platform Service",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
    )
    app.state.store = exp_store
    app.state.rate_limiter = limiter
    app.state.mcp_server = mcp
    app.state.github_settings = gh_cfg

    _register_problem_handlers(app)
    _register_rate_limit_middleware(app, limiter)

    @app.get("/healthz", tags=["system"])
    async def healthcheck() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "finitum-platform",
            "version": "0.1.0",
            "app_slug": gh_cfg.app_slug,
            "configured": gh_cfg.is_configured,
        }

    app.include_router(_build_science_router(mcp))
    app.include_router(_build_experiments_router(exp_store))
    app.include_router(
        create_github_webhook_router(
            gh_cfg,
            http_transport=github_http_transport,
            include_healthz=False,
        )
    )
    if gh_cfg.enable_manifest_setup:
        app.include_router(
            create_manifest_setup_router(
                gh_cfg,
                env_output_path=manifest_env_output_path,
                http_transport=github_http_transport,
            )
        )
    return app


__all__ = [
    "CreateExperimentRequest",
    "PlatformProblemError",
    "build_problem_json",
    "create_platform_app",
]
