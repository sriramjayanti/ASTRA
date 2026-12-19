"""
ASTRA Phase-2 Secured FastAPI Server (R3 + R4).
Features:
  - JWT + bcrypt login for roles 'analyst' and 'admin' (403 on wrong role)
  - Strict Pydantic input validation + path-traversal guards
  - Sliding-window rate limiting (429 when exceeded)
  - Persistent audit logging (user, time, action) viewable by admin only
  - Global exception handlers (never crashes) & sensitive-field redaction
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from phase2.security import (
    AuditLogger,
    SlidingWindowRateLimiter,
    UserStore,
    create_access_token,
    load_env_file,
    redact_sensitive,
    require_role,
)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    password: str = Field(..., min_length=4, max_length=128)


class AnalyzeRequest(BaseModel):
    capture_file: str = Field(..., min_length=1, max_length=260)
    top_k: int = Field(default=5, ge=1, le=10)
    fast_triage: bool = Field(default=True)

    @field_validator("capture_file")
    @classmethod
    def no_traversal(cls, v: str) -> str:
        if ".." in Path(v).parts:
            raise ValueError("Path traversal ('..') is not allowed")
        return v


class ExportReportRequest(BaseModel):
    capture_file: str = Field(..., min_length=1, max_length=260)
    formats: List[str] = Field(default=["html", "pdf"])
    include_sigmf: bool = Field(default=True)

    @field_validator("capture_file")
    @classmethod
    def no_traversal(cls, v: str) -> str:
        if ".." in Path(v).parts:
            raise ValueError("Path traversal ('..') is not allowed")
        return v

    @field_validator("formats")
    @classmethod
    def valid_formats(cls, v: List[str]) -> List[str]:
        allowed = {"html", "pdf"}
        cleaned = [f.lower() for f in v if f.lower() in allowed]
        if not cleaned:
            raise ValueError("formats must contain 'html' and/or 'pdf'")
        return cleaned


class BatchRunRequest(BaseModel):
    input_dir: str = Field(..., min_length=1, max_length=260)
    limit: int = Field(default=50, ge=1, le=200)
    fast_triage: bool = Field(default=True)
    export_reports: bool = Field(default=False)

    @field_validator("input_dir")
    @classmethod
    def no_traversal(cls, v: str) -> str:
        if ".." in Path(v).parts:
            raise ValueError("Path traversal ('..') is not allowed")
        return v


class CreateUserRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    password: str = Field(..., min_length=8, max_length=128)
    role: str = Field(..., pattern=r"^(analyst|admin)$")


class SetActiveRequest(BaseModel):
    active: bool


def _safe_resolve_under(base_dir: Path, rel_or_name: str) -> Path:
    base = base_dir.resolve()
    cand = Path(rel_or_name)
    target = (cand if cand.is_absolute() else (base / cand)).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: path is outside the allowed capture directory",
        ) from exc
    if not target.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Capture not found: {rel_or_name}")
    return target


def create_app(
    *,
    capture_root: Optional[str | Path] = None,
    export_root: Optional[str | Path] = None,
    audit_log_path: Optional[str | Path] = None,
    rate_limit_per_min: Optional[int] = None,
    login_rate_limit_per_min: Optional[int] = None,
) -> FastAPI:
    load_env_file()

    cap_dir = Path(capture_root or os.environ.get("ASTRA_CAPTURE_ROOT", "test_signals")).resolve()
    exp_dir = Path(export_root or os.environ.get("ASTRA_EXPORT_ROOT", "docs/exports")).resolve()
    audit_file = Path(audit_log_path or os.environ.get("ASTRA_AUDIT_LOG_PATH", "docs/audit_log.jsonl"))

    api_rpm = rate_limit_per_min or int(os.environ.get("ASTRA_RATE_LIMIT_PER_MIN", "30"))
    login_rpm = login_rate_limit_per_min or int(os.environ.get("ASTRA_LOGIN_RATE_LIMIT_PER_MIN", "10"))

    user_store = UserStore()
    audit = AuditLogger(audit_file)
    api_limiter = SlidingWindowRateLimiter(max_requests=api_rpm, window_seconds=60)
    login_limiter = SlidingWindowRateLimiter(max_requests=login_rpm, window_seconds=60)

    application = FastAPI(title="ASTRA Phase-2 Secured API", version="2.0.0")
    application.state.user_store = user_store
    application.state.audit = audit
    application.state.api_limiter = api_limiter
    application.state.login_limiter = login_limiter

    @application.exception_handler(RequestValidationError)
    async def validation_exc_handler(_req: Request, exc: RequestValidationError):
        # Do not echo submitted values back: a password that fails length/pattern
        # validation must never be reflected in an HTTP response.
        safe_details = []
        for err in exc.errors():
            item = {k: v for k, v in err.items() if k not in ("input", "ctx")}
            item["loc"] = list(err.get("loc", []))
            safe_details.append(item)
        return JSONResponse(
            status_code=422,
            content={"error": "Validation failed", "details": jsonable_encoder(safe_details)},
        )

    @application.exception_handler(Exception)
    async def generic_exc_handler(_req: Request, exc: Exception):
        try:
            audit.record("system", "system", "UNHANDLED_ERROR", _req.url.path, 500, type(exc).__name__)
        except Exception:
            pass
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": "Internal server error"},
        )

    @application.get("/health")
    def health():
        return {"status": "ok", "service": "ASTRA Phase-2 API"}

    @application.post("/auth/login", dependencies=[Depends(login_limiter.dependency("login"))])
    def login(req: LoginRequest):
        user = user_store.authenticate(req.username, req.password)
        if user is None:
            audit.record(req.username, "unknown", "LOGIN_FAILED", "/auth/login", 401, "Invalid credentials")
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password")
        token = create_access_token(user.username, user.role)
        audit.record(user.username, user.role, "LOGIN_SUCCESS", "/auth/login", 200, "Issued JWT")
        return {
            "access_token": token,
            "token_type": "bearer",
            "user": user.to_public_dict(),
        }

    @application.post(
        "/api/analyze",
        dependencies=[Depends(api_limiter.dependency("analyze"))],
    )
    def analyze_capture(req: AnalyzeRequest, user: Dict[str, Any] = Depends(require_role("analyst", "admin"))):
        # Heavy ML imports are deferred until the endpoint is actually called.
        from astra_cli.analyze import load_iq_file, run_full_pipeline

        target = _safe_resolve_under(cap_dir, req.capture_file)
        iq, fs = load_iq_file(target)
        res = run_full_pipeline(
            iq_data=iq,
            sample_rate=float(fs),
            source_name=target.name,
            top_k=req.top_k,
            device="auto",
            fast_triage=req.fast_triage,
        )
        audit.record(user["username"], user["role"], "ANALYZE_CAPTURE", target.name, 200, f"mod={res.get('final', {}).get('modulation')}")
        return redact_sensitive({
            "source": target.name,
            "final": res.get("final"),
            "stages": {
                "modulation": res.get("stages", {}).get("modulation"),
                "symbol_rate": res.get("stages", {}).get("symbol_rate"),
                "synchronization": res.get("stages", {}).get("synchronization"),
                "validation": res.get("stages", {}).get("validation"),
                "pipeline_scorer": res.get("stages", {}).get("pipeline_scorer"),
            },
        })

    @application.post(
        "/api/report/export",
        dependencies=[Depends(api_limiter.dependency("export"))],
    )
    def export_report(req: ExportReportRequest, user: Dict[str, Any] = Depends(require_role("analyst", "admin"))):
        from astra_cli.analyze import load_iq_file, run_full_pipeline
        from phase2.reporting import export_analyst_report, export_sigmf

        target = _safe_resolve_under(cap_dir, req.capture_file)
        iq, fs = load_iq_file(target)
        res = run_full_pipeline(iq_data=iq, sample_rate=float(fs), source_name=target.name, top_k=5, device="auto", fast_triage=True)
        out: Dict[str, Any] = export_analyst_report(iq, fs, res, exp_dir, target.stem, formats=req.formats)
        if req.include_sigmf:
            out.update(export_sigmf(iq, fs, res, exp_dir / "sigmf", target.stem, author=user["username"]))
        audit.record(user["username"], user["role"], "EXPORT_REPORT", target.name, 200, f"formats={req.formats}")
        return {"source": target.name, "exported": out}

    @application.post(
        "/api/batch",
        dependencies=[Depends(api_limiter.dependency("batch"))],
    )
    def batch_process(req: BatchRunRequest, user: Dict[str, Any] = Depends(require_role("admin"))):
        from phase2.reporting import run_batch_folder

        in_dir = _safe_resolve_under(cap_dir, req.input_dir)
        if not in_dir.is_dir():
            raise HTTPException(status_code=400, detail="input_dir must be a directory")
        batch_out = exp_dir / f"batch_{in_dir.name}"
        summary = run_batch_folder(in_dir, batch_out, limit=req.limit, fast_triage=req.fast_triage, export_reports=req.export_reports)
        audit.record(user["username"], user["role"], "BATCH_RUN", in_dir.name, 200, f"count={summary['count']}")
        return {
            "count": summary["count"],
            "crc_pass_count": summary["crc_pass_count"],
            "elapsed_s": summary["elapsed_s"],
            "csv_path": summary["csv_path"],
            "json_path": summary["json_path"],
            "html_path": summary["html_path"],
        }

    @application.get(
        "/api/audit-logs",
        dependencies=[Depends(api_limiter.dependency("audit"))],
    )
    def get_audit_logs(
        limit: int = Query(default=50, ge=1, le=500),
        user: Dict[str, Any] = Depends(require_role("admin")),
    ):
        audit.record(user["username"], user["role"], "AUDIT_VIEW", "/api/audit-logs", 200, f"limit={limit}")
        return {"entries": audit.read_entries(limit=limit)}

    @application.post(
        "/api/admin/users",
        dependencies=[Depends(api_limiter.dependency("admin_users"))],
    )
    def create_user(req: CreateUserRequest, user: Dict[str, Any] = Depends(require_role("admin"))):
        created = user_store.add_user(req.username, req.password, req.role)
        audit.record(user["username"], user["role"], "USER_CREATE", req.username, 201, f"role={req.role}")
        return JSONResponse(status_code=status.HTTP_201_CREATED, content={"user": created.to_public_dict()})

    @application.get(
        "/api/admin/users",
        dependencies=[Depends(api_limiter.dependency("admin_users"))],
    )
    def list_users(user: Dict[str, Any] = Depends(require_role("admin"))):
        audit.record(user["username"], user["role"], "USER_LIST", "/api/admin/users", 200, "")
        return {"users": user_store.list_users()}

    @application.post(
        "/api/admin/users/{username}/active",
        dependencies=[Depends(api_limiter.dependency("admin_users"))],
    )
    def set_user_active(username: str, req: SetActiveRequest, user: Dict[str, Any] = Depends(require_role("admin"))):
        if username not in {u["username"] for u in user_store.list_users()}:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
        rec = user_store.set_active(username, bool(req.active))
        audit.record(user["username"], user["role"], "USER_ACTIVE", username, 200, f"active={bool(req.active)}")
        return {"user": rec.to_public_dict() if rec else None}

    return application


def __getattr__(name: str):
    """Lazily build the default ASGI app so importing R4 is fast in the GUI."""
    if name == "app":
        return create_app()
    raise AttributeError(name)
