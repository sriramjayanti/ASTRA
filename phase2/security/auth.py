"""
ASTRA Phase-2 R4: Authentication & Role-Based Access Control (JWT + bcrypt).
Roles: 'analyst', 'admin'.
"""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer


VALID_ROLES = ("analyst", "admin")
_BEARER = HTTPBearer(auto_error=False)


def load_env_file(env_path: str | Path = ".env") -> None:
    """Loads key=value pairs from .env into os.environ without overwriting existing vars."""
    p = Path(env_path)
    if not p.exists():
        # Fall back to the repository-root .env so the app works when launched
        # from a different working directory.
        root_env = Path(__file__).resolve().parents[2] / ".env"
        if root_env.exists():
            p = root_env
        else:
            return
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _get_jwt_secret() -> str:
    load_env_file()
    sec = os.environ.get("ASTRA_JWT_SECRET")
    if not sec:
        raise RuntimeError(
            "ASTRA_JWT_SECRET is not configured. Copy .env.example to .env and set a strong secret."
        )
    return sec


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


@dataclass
class UserRecord:
    username: str
    role: str
    password_hash: str
    active: bool = True

    def to_public_dict(self) -> Dict[str, str]:
        return {"username": self.username, "role": self.role, "active": bool(self.active)}


class UserStore:
    """In-memory bcrypt-hashed user store seeded from .env.

    Passwords and the JWT secret are configuration, never code constants.
    Copy .env.example to .env and set strong values before running R4.
    """

    def __init__(self) -> None:
        load_env_file()
        self._users: Dict[str, UserRecord] = {}
        analyst_pw = os.environ.get("ASTRA_ANALYST_PASSWORD")
        admin_pw = os.environ.get("ASTRA_ADMIN_PASSWORD")
        if not analyst_pw or not admin_pw:
            raise RuntimeError(
                "R4 credentials are not configured. Set ASTRA_ANALYST_PASSWORD and "
                "ASTRA_ADMIN_PASSWORD in .env (see .env.example)."
            )
        self.add_user("analyst", analyst_pw, "analyst")
        self.add_user("admin", admin_pw, "admin")

    def add_user(self, username: str, password: str, role: str) -> UserRecord:
        if role not in VALID_ROLES:
            raise ValueError(f"Invalid role '{role}'. Must be one of {VALID_ROLES}")
        rec = UserRecord(username=username, role=role, password_hash=hash_password(password))
        self._users[username] = rec
        return rec

    def authenticate(self, username: str, password: str) -> Optional[UserRecord]:
        rec = self._users.get(username)
        if rec is None or not rec.active or not verify_password(password, rec.password_hash):
            return None
        return rec

    def get(self, username: str) -> Optional[UserRecord]:
        return self._users.get(username)

    def set_active(self, username: str, active: bool) -> Optional[UserRecord]:
        rec = self._users.get(username)
        if rec is not None:
            rec.active = bool(active)
        return rec

    def list_users(self) -> list[Dict[str, Any]]:
        return [u.to_public_dict() for u in self._users.values()]


def create_access_token(username: str, role: str, ttl_minutes: Optional[int] = None) -> str:
    ttl = ttl_minutes or int(os.environ.get("ASTRA_JWT_TTL_MINUTES", "120"))
    now = datetime.now(timezone.utc)
    payload = {
        "sub": username,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=ttl)).timestamp()),
    }
    return jwt.encode(payload, _get_jwt_secret(), algorithm="HS256")


def decode_access_token(token: str) -> Dict[str, Any]:
    try:
        return jwt.decode(token, _get_jwt_secret(), algorithms=["HS256"])
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired") from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid authentication token") from exc


def get_current_user(credentials: Optional[HTTPAuthorizationCredentials] = Depends(_BEARER)) -> Dict[str, Any]:
    if credentials is None or not credentials.credentials:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing bearer token")
    claims = decode_access_token(credentials.credentials)
    role = claims.get("role")
    if role not in VALID_ROLES:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid user role")
    return {"username": str(claims.get("sub", "")), "role": str(role)}


def require_role(*allowed_roles: str) -> Callable:
    def _dep(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        if user.get("role") not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.get('role')}' is not authorized for this action (requires {list(allowed_roles)}).",
            )
        return user

    return _dep
