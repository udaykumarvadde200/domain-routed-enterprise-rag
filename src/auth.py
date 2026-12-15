"""FastAPI Dependency Injection for Supabase Auth + Role-Based Access Control."""

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import httpx
from pydantic import BaseModel

load_dotenv()

RoleName = Literal["simple_user", "healthcare_analyst", "manager"]
DomainName = Literal["simple_rag", "covidqa"]

ROLE_CONFIG: dict[str, dict] = {
    "simple_user": {
        "label": "Simple RAG User (Your Documents)",
        "allowed_domains": ["simple_rag"],
        "default_domain": "simple_rag",
        "can_view_sources": True,
    },
    "healthcare_analyst": {
        "label": "Healthcare Analyst (covidqa)",
        "allowed_domains": ["covidqa"],
        "default_domain": "covidqa",
        "can_view_sources": True,
    },
    "manager": {
        "label": "Manager (All Modes)",
        "allowed_domains": ["covidqa", "simple_rag"],
        "default_domain": "covidqa",
        "can_view_sources": True,
    },
}

_DEV_SECRET = (os.getenv("RAG_AUTH_SECRET") or "").encode("utf-8") or os.urandom(32)
_security = HTTPBearer(auto_error=False)


class AuthUser(BaseModel):
    user_id: str
    email: str
    role: RoleName
    label: str
    allowed_domains: list[str]
    default_domain: str
    can_view_sources: bool
    access_token: str
    auth_provider: str


def supabase_auth_configured() -> bool:
    return bool(os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_ANON_KEY"))


def dev_auth_enabled() -> bool:
    return os.getenv("ALLOW_DEV_AUTH", "false").lower() == "true"


def strict_roles_enabled() -> bool:
    return os.getenv("STRICT_SUPABASE_ROLES", "true").lower() == "true"


def _sign_dev_token(payload: dict) -> str:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii")
    sig = hmac.new(_DEV_SECRET, b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"dev.{b64}.{sig}"


def _verify_dev_token(token: str) -> dict | None:
    parts = token.split(".")
    if len(parts) != 3 or parts[0] != "dev":
        return None
    _, b64, sig = parts
    expected = hmac.new(_DEV_SECRET, b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        data = json.loads(base64.urlsafe_b64decode(b64.encode("ascii")).decode("utf-8"))
        if data.get("exp", 0) < time.time():
            return None
        return data
    except Exception:
        return None


def _build_auth_user(user_id: str, email: str, role: str, token: str, provider: str) -> AuthUser:
    resolved_role: RoleName = role if role in ROLE_CONFIG else "simple_user"  # type: ignore[assignment]
    cfg = ROLE_CONFIG[resolved_role]
    return AuthUser(
        user_id=user_id,
        email=email,
        role=resolved_role,
        label=cfg["label"],
        allowed_domains=cfg["allowed_domains"],
        default_domain=cfg["default_domain"],
        can_view_sources=cfg["can_view_sources"],
        access_token=token,
        auth_provider=provider,
    )


def login_user(email: str, password: str, role_hint: RoleName = "simple_user") -> AuthUser:
    """Authenticate via Supabase Auth if configured, otherwise issue a signed local dev token."""
    if supabase_auth_configured():
        url = os.environ["SUPABASE_URL"].rstrip("/")
        anon_key = os.environ["SUPABASE_ANON_KEY"]
        resp = httpx.post(
            f"{url}/auth/v1/token?grant_type=password",
            headers={"apikey": anon_key, "Content-Type": "application/json"},
            json={"email": email.strip(), "password": password},
            timeout=15.0,
        )
        if resp.status_code != 200:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid Supabase email or password.",
            )
        data = resp.json()
        supa_user = data.get("user") or {}
        fallback_role = "simple_user" if strict_roles_enabled() else role_hint
        meta_role = (supa_user.get("app_metadata") or {}).get("role") or fallback_role
        return _build_auth_user(
            user_id=str(supa_user.get("id", email)),
            email=str(supa_user.get("email", email)),
            role=str(meta_role),
            token=str(data["access_token"]),
            provider="supabase",
        )

    if not dev_auth_enabled():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Supabase Auth is not configured and ALLOW_DEV_AUTH is disabled.",
        )

    # Local dev fallback (explicitly opted in via ALLOW_DEV_AUTH=true)
    user_id = f"dev_{hashlib.sha256(email.strip().lower().encode()).hexdigest()[:12]}"
    token = _sign_dev_token(
        {
            "sub": user_id,
            "email": email.strip(),
            "role": role_hint,
            "exp": int(time.time()) + 86400,
        }
    )
    return _build_auth_user(user_id=user_id, email=email.strip(), role=role_hint, token=token, provider="local_dev")


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_security),
    x_user_role: str | None = Header(default=None, alias="X-User-Role"),
) -> AuthUser:
    """FastAPI dependency: verify Bearer JWT via Supabase Auth (or local dev token)."""
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in and send Authorization: Bearer <token>.",
        )
    token = credentials.credentials

    if supabase_auth_configured():
        if token.startswith("dev."):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Dev tokens are disabled when Supabase Auth is configured.",
            )
        url = os.environ["SUPABASE_URL"].rstrip("/")
        anon_key = os.environ["SUPABASE_ANON_KEY"]
        resp = httpx.get(
            f"{url}/auth/v1/user",
            headers={"apikey": anon_key, "Authorization": f"Bearer {token}"},
            timeout=15.0,
        )
        if resp.status_code != 200:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired Supabase access token.",
            )
        supa_user = resp.json()
        fallback_role = "simple_user" if strict_roles_enabled() else (x_user_role if x_user_role in ROLE_CONFIG else "simple_user")
        meta_role = (supa_user.get("app_metadata") or {}).get("role") or fallback_role
        return _build_auth_user(
            user_id=str(supa_user.get("id", "")),
            email=str(supa_user.get("email", "")),
            role=str(meta_role),
            token=token,
            provider="supabase",
        )

    if not dev_auth_enabled():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Supabase Auth is required (ALLOW_DEV_AUTH is disabled).",
        )

    dev_payload = _verify_dev_token(token)
    if dev_payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token.",
        )
    return _build_auth_user(
        user_id=str(dev_payload["sub"]),
        email=str(dev_payload["email"]),
        role=str(dev_payload["role"]),
        token=token,
        provider="local_dev",
    )


def require_upload_access(user: AuthUser = Depends(get_current_user)) -> AuthUser:
    """FastAPI dependency: allow only roles authorized for user-document upload ('simple_rag')."""
    if "simple_rag" not in user.allowed_domains:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Access denied: role '{user.label}' cannot upload personal documents.",
        )
    return user
