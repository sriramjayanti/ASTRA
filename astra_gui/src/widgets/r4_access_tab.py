"""
R4 — Role-Based Access, Protection, Admin Dashboard & Audit Log.
Supports Phase-2 roles (admin, analyst, student) + extensible 7-role matrix,
resource-level capture authorization, hashed credentials (.env), rate limiting (429),
403 Forbidden enforcement, and immutable admin-only audit log.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core.i18n import I18nManager
from ..core.rbac import (
    ACTIONS,
    ALL_ROLES,
    PERMISSION_MATRIX,
    ROLE_LABELS,
    SAMPLE_RESOURCES,
    can_access_capture,
    has_role_permission,
)
from ..theme.styles import get_semantic_badge_style
from .responsive_helpers import ResponsivePair, make_badge, make_card, make_scroll_screen

ROOT = Path(__file__).resolve().parents[3]


class SlidingWindowRateLimiter:
    """Sliding-window rate limiter returning 429 when exceeded."""

    def __init__(self, max_calls: int = 5, window_seconds: float = 10.0):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._timestamps: List[float] = []

    def allow(self) -> bool:
        now = time.monotonic()
        self._timestamps = [t for t in self._timestamps if (now - t) < self.window_seconds]
        if len(self._timestamps) >= self.max_calls:
            return False
        self._timestamps.append(now)
        return True


class R4AccessAuditTab(QWidget):
    alert_event = Signal(str, str)  # (kind, key) for R5 voice/global banner
    """R4: Role-Based Access, Admin Dashboard, Resource Protection & Audit Log."""

    role_changed = Signal(str, str)  # (username, role)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        # Real R4 FastAPI app exercised in-process through Starlette's TestClient.
        # No credentials, tokens or audit rows are simulated in this widget.
        self.current_user = ""
        self.current_role = ""
        self.session_active = False
        self._token: Optional[str] = None
        self._api_client: Any = None
        self._api_app: Any = None
        self._api_loading: bool = False
        self._api_error: str = ""
        self._api_lock = threading.Lock()
        self._limiter = SlidingWindowRateLimiter(max_calls=5, window_seconds=10.0)
        self._users: List[Dict[str, object]] = []
        self._audit_rows: List[Dict[str, str]] = []

        capture_root = Path(os.environ.get("ASTRA_CAPTURE_ROOT", "test_signals"))
        if not capture_root.is_absolute():
            capture_root = ROOT / capture_root
        export_root = ROOT / "docs" / "exports"
        audit_path = ROOT / os.environ.get("ASTRA_AUDIT_LOG_PATH", "docs/audit_log.jsonl")
        self._audit_log_path = audit_path
        self._api_config = {
            "capture_root": capture_root,
            "export_root": export_root,
            "audit_log_path": audit_path,
            "rate_limit_per_min": int(os.environ.get("ASTRA_RATE_LIMIT_PER_MIN", "30")),
            "login_rate_limit_per_min": int(os.environ.get("ASTRA_LOGIN_RATE_LIMIT_PER_MIN", "5")),
        }
        self._build_ui()  # layout preserved; data is API-backed
        self._refresh_views()
        # Building the FastAPI app imports ML/reporting code.  Do it off the GUI
        # thread so the white workstation appears immediately; login waits only
        # for this small app build if the user clicks unusually fast.
        self._start_api_warmup()

    def _start_api_warmup(self) -> None:
        if self._api_app is not None or self._api_loading:
            return
        self._api_loading = True

        def _warm() -> None:
            try:
                from phase2.api import create_app

                app = create_app(**self._api_config)
                with self._api_lock:
                    self._api_app = app
            except Exception as exc:  # configuration/import failure must surface, not crash
                self._api_error = f"{type(exc).__name__}: {exc}"
            finally:
                self._api_loading = False

        threading.Thread(target=_warm, name="astra-r4-api-warmup", daemon=True).start()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll, _, lay = make_scroll_screen()
        outer.addWidget(scroll)

        t_lbl = QLabel("R4: Role-Based Access, Protection & Audit Log")
        t_lbl.setObjectName("ScreenTitle")
        t_lbl.setWordWrap(True)
        s_lbl = QLabel("Authentication, 7-role RBAC matrix, resource-level capture isolation, rate limiting (429), and admin-only audit trail.")
        s_lbl.setObjectName("MutedLabel")
        s_lbl.setWordWrap(True)
        lay.addWidget(t_lbl)
        lay.addWidget(s_lbl)

        # 1. Login & Session Card + Protection Status Card
        self.session_badge = make_badge("Signed out", "neutral")
        login_card, login_lay = make_card("Authentication & Session", self.session_badge)
        in_row = QHBoxLayout()
        in_row.setSpacing(8)
        self.user_input = QLineEdit("")
        self.user_input.setPlaceholderText("Username (analyst / admin)")
        in_row.addWidget(self.user_input, 1)

        self.pass_input = QLineEdit()
        self.pass_input.setEchoMode(QLineEdit.Password)
        self.pass_input.setPlaceholderText("Password from .env (never hardcoded in the UI)")
        in_row.addWidget(self.pass_input, 1)
        self.pass_toggle_btn = self._make_password_toggle(self.pass_input, "Toggle login password visibility")
        in_row.addWidget(self.pass_toggle_btn)
        login_lay.addLayout(in_row)

        btn_row1 = QHBoxLayout()
        btn_row1.setSpacing(6)
        b_an = QPushButton("Sign In: Analyst")
        b_an.clicked.connect(lambda: self._attempt_login("analyst"))
        btn_row1.addWidget(b_an)

        b_ad = QPushButton("Sign In: Admin")
        b_ad.setObjectName("PrimaryButton")
        b_ad.clicked.connect(lambda: self._attempt_login("admin"))
        btn_row1.addWidget(b_ad)

        b_st = QPushButton("Sign In: Student")
        b_st.clicked.connect(lambda: self._attempt_login("student"))
        btn_row1.addWidget(b_st)
        login_lay.addLayout(btn_row1)

        btn_row2 = QHBoxLayout()
        btn_row2.setSpacing(6)
        self.btn_429 = QPushButton("Test Rate Limit (429)")
        self.btn_429.clicked.connect(self._test_rate_limit)
        btn_row2.addWidget(self.btn_429)

        b_revoke = QPushButton("Revoke Session")
        b_revoke.clicked.connect(self._revoke_session)
        btn_row2.addWidget(b_revoke)
        login_lay.addLayout(btn_row2)

        prot_card, prot_lay = make_card("Security Architecture", make_badge("Enforced", "pass"))
        kv_grid = QGridLayout()
        kv_grid.setSpacing(8)
        items = [
            ("Hashing", "bcrypt + JWT secret (.env)"),
            ("AuthZ Layers", "Role + Resource Scope"),
            ("Rate Limit", "5 req / 10s (HTTP 429)"),
            ("Audit Log", "Admin-only · payloads excluded"),
        ]
        for idx, (k, v) in enumerate(items):
            box = QFrame()
            box.setStyleSheet("background-color: #F7F8FA; border: 1px solid #E2E8F0; border-radius: 8px;")
            bl = QVBoxLayout(box)
            bl.setContentsMargins(10, 8, 10, 8)
            kl = QLabel(k)
            kl.setObjectName("MutedLabel")
            vl = QLabel(v)
            vl.setStyleSheet("font-family: Consolas, monospace; font-size: 12px; font-weight: 700; color: #1E293B;")
            bl.addWidget(kl)
            bl.addWidget(vl)
            kv_grid.addWidget(box, idx // 2, idx % 2)
        prot_lay.addLayout(kv_grid)
        lay.addWidget(ResponsivePair(login_card, prot_card))

        # Status / 401 / 403 / 429 Banner
        self.alert_banner = QLabel("")
        self.alert_banner.setVisible(False)
        self.alert_banner.setWordWrap(True)
        lay.addWidget(self.alert_banner)

        # 2. Resource-Level Capture Authorization Test
        res_card, res_lay = make_card("Resource-Level Capture Access & Data Classification", make_badge("Isolated Storage", "neutral"))
        res_row = QHBoxLayout()
        res_row.setSpacing(8)
        self.resource_combo = QComboBox()
        for r in SAMPLE_RESOURCES:
            self.resource_combo.addItem(f"{r.capture_id} [{r.classification}] — {r.label}")
        res_row.addWidget(self.resource_combo, 1)

        btn_req = QPushButton("Request Capture Access")
        btn_req.setObjectName("PrimaryButton")
        btn_req.clicked.connect(self._test_resource_access)
        res_row.addWidget(btn_req)
        res_lay.addLayout(res_row)
        lay.addWidget(res_card)

        # 3. Administrator Dashboard (Admin Only)
        self.admin_card, admin_lay = make_card("Administrator Dashboard (System Health, Users & Models)", make_badge("Admin Only", "warn"))
        health_lbl = QLabel(
            "System Health: OK  |  SDR Devices: KiwiSDR + Local OTA  |  Active Jobs: 0  |  "
            "Models: ResNet1D-V2, SpectrogramCNN-2D, XGBoost-Ranker  |  Storage: Private Local Dir"
        )
        health_lbl.setObjectName("MutedLabel")
        health_lbl.setWordWrap(True)
        admin_lay.addWidget(health_lbl)

        u_ctrl = QHBoxLayout()
        u_ctrl.setSpacing(6)
        self.new_user_edit = QLineEdit()
        self.new_user_edit.setPlaceholderText("New username (e.g. analyst03)")
        u_ctrl.addWidget(self.new_user_edit, 1)

        self.new_pass_edit = QLineEdit()
        self.new_pass_edit.setEchoMode(QLineEdit.Password)
        self.new_pass_edit.setPlaceholderText("Temporary password (min 8 chars)")
        u_ctrl.addWidget(self.new_pass_edit, 1)
        self.new_pass_toggle_btn = self._make_password_toggle(self.new_pass_edit, "Toggle temporary password visibility")
        u_ctrl.addWidget(self.new_pass_toggle_btn)

        self.new_role_combo = QComboBox()
        for r_key in ALL_ROLES:
            self.new_role_combo.addItem(ROLE_LABELS[r_key], r_key)
        self.new_role_combo.setCurrentIndex(1)
        u_ctrl.addWidget(self.new_role_combo)

        btn_add_u = QPushButton("Create User")
        btn_add_u.setObjectName("PrimaryButton")
        btn_add_u.clicked.connect(self._create_user)
        u_ctrl.addWidget(btn_add_u)

        btn_deact = QPushButton("Toggle Active")
        btn_deact.clicked.connect(self._toggle_user_active)
        u_ctrl.addWidget(btn_deact)
        admin_lay.addLayout(u_ctrl)

        self.user_table = QTableWidget(0, 4)
        self.user_table.setHorizontalHeaderLabels(["Username", "Role", "Assigned Projects", "Status"])
        self.user_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.user_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.user_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.user_table.setMinimumHeight(140)
        admin_lay.addWidget(self.user_table)
        lay.addWidget(self.admin_card)

        # 4. Admin / Auditor Audit Log Card
        self.role_badge = make_badge("Signed out", "neutral")
        audit_card, audit_lay = make_card("Audit Log (Admin Only — Payloads & Secrets Excluded)", self.role_badge)
        self.forbidden_banner = QLabel(
            "403 Forbidden: Current role does not have permission to view the admin audit log. Sign in as Admin to inspect critical actions."
        )
        self.forbidden_banner.setWordWrap(True)
        self.forbidden_banner.setStyleSheet("background-color: #FCE8E6; color: #9A3B36; border: 1px solid #F2CFCB; border-radius: 8px; padding: 10px;")
        audit_lay.addWidget(self.forbidden_banner)

        self.audit_table = QTableWidget(0, 6)
        self.audit_table.setHorizontalHeaderLabels(["Time", "User", "Role", "Action", "Resource", "Outcome"])
        self.audit_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.audit_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.audit_table.setMinimumHeight(180)
        audit_lay.addWidget(self.audit_table)
        lay.addWidget(audit_card)

        # 5. Extensible 7-Role Permission Matrix
        mat_card, mat_lay = make_card("Role Permission Matrix (Phase-2 + Future Expansion)", make_badge("7 Roles", "neutral"))
        self.matrix_table = QTableWidget(len(ACTIONS), len(ALL_ROLES) + 1)
        self.matrix_table.setHorizontalHeaderLabels(["Action"] + [ROLE_LABELS[r] for r in ALL_ROLES])
        self.matrix_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.matrix_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.matrix_table.setMinimumHeight(260)
        for r_idx, act in enumerate(ACTIONS):
            self.matrix_table.setItem(r_idx, 0, QTableWidgetItem(act.replace("_", " ").title()))
            for c_idx, role_key in enumerate(ALL_ROLES):
                lvl = PERMISSION_MATRIX[role_key][act]
                txt = "No" if lvl == "deny" else ("Yes" if lvl == "allow" else lvl.replace("_", " ").title())
                it = QTableWidgetItem(txt)
                it.setTextAlignment(Qt.AlignCenter)
                self.matrix_table.setItem(r_idx, c_idx + 1, it)
        mat_lay.addWidget(self.matrix_table)
        lay.addWidget(mat_card)
        lay.addStretch()

    @staticmethod
    def _make_password_toggle(line_edit: QLineEdit, accessible_name: str) -> QPushButton:
        """Create a compact Show/Hide toggle button bound to a password QLineEdit."""
        btn = QPushButton("Show")
        btn.setCheckable(True)
        btn.setFixedWidth(58)
        btn.setMinimumHeight(30)
        btn.setAccessibleName(accessible_name)
        btn.setToolTip("Show or hide password")

        def _toggle(checked: bool) -> None:
            line_edit.setEchoMode(QLineEdit.Normal if checked else QLineEdit.Password)
            btn.setText("Hide" if checked else "Show")

        btn.toggled.connect(_toggle)
        return btn

    def _show_alert(self, msg: str, kind: str = "warn") -> None:
        styles = {
            "pass": "background-color: #E6F4EA; color: #2E6F40; border: 1px solid #C5E2CE;",
            "warn": "background-color: #FEF7E0; color: #8A6116; border: 1px solid #F3E2AE;",
            "fail": "background-color: #FCE8E6; color: #9A3B36; border: 1px solid #F2CFCB;",
        }
        i = I18nManager.instance()
        icon = {"pass": "✓", "warn": "!", "fail": "✕"}.get(kind, "•")
        display = msg
        if "403" in msg:
            display = i.t("err.403")
            self.alert_event.emit("fail", "403")
        elif "429" in msg:
            display = i.t("err.429")
            self.alert_event.emit("warn", "429")
        elif "401" in msg:
            display = i.t("err.401")
            self.alert_event.emit("fail", "403")
        self.alert_banner.setText(f"{icon}  {display}")
        self.alert_banner.setStyleSheet(styles.get(kind, styles["warn"]) + " border-radius: 8px; padding: 10px;")
        self.alert_banner.setVisible(True)

    def _api_request(self, method: str, path: str, **kwargs: Any) -> Any:
        """Performs a real R4 API request; failures are surfaced, never raised into Qt."""
        if self._api_client is None:
            # Wait for the background app build if the user clicks before it is
            # ready (normally already finished by the time R4 is opened).
            deadline = time.monotonic() + 8.0
            while self._api_app is None and self._api_loading and time.monotonic() < deadline:
                time.sleep(0.05)
            if self._api_app is None:
                if self._api_error:
                    err_text = str(self._api_error)
                    if "ModuleNotFoundError" in err_text or "No module named" in err_text:
                        self._show_alert(
                            f"R4 API unavailable ({err_text}). Run .\\start_astra_r5.cmd or: pip install -r requirements.txt",
                            "fail",
                        )
                    elif "ASTRA_JWT_SECRET" in err_text or "R4 credentials are not configured" in err_text:
                        self._show_alert(
                            "R4 API unavailable: copy .env.example to .env and set ASTRA_JWT_SECRET, ASTRA_ANALYST_PASSWORD, and ASTRA_ADMIN_PASSWORD.",
                            "fail",
                        )
                    else:
                        self._show_alert(f"R4 API unavailable: {err_text}", "fail")
                else:
                    self._show_alert("R4 API is still starting; please retry in a moment.", "warn")
                return None
            try:
                from fastapi.testclient import TestClient

                self._api_client = TestClient(self._api_app)
            except Exception as exc:
                if isinstance(exc, ModuleNotFoundError):
                    self._show_alert(
                        f"R4 API unavailable ({type(exc).__name__}: {exc}). Run .\\start_astra_r5.cmd or: pip install -r requirements.txt",
                        "fail",
                    )
                else:
                    self._show_alert(f"R4 API unavailable: {type(exc).__name__}: {exc}", "fail")
                return None
        headers = dict(kwargs.pop("headers", {}) or {})
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        try:
            return self._api_client.request(method, path, headers=headers, **kwargs)
        except Exception as exc:
            self._show_alert(f"R4 API error: {type(exc).__name__}: {exc}", "fail")
            return None

    def _fetch_users(self) -> None:
        resp = self._api_request("GET", "/api/admin/users")
        if resp is not None and resp.status_code == 200:
            self._users = list(resp.json().get("users", []))

    def _fetch_audit(self) -> None:
        resp = self._api_request("GET", "/api/audit-logs", params={"limit": 100})
        if resp is None:
            return
        if resp.status_code == 200:
            self._audit_rows = []
            for e in resp.json().get("entries", []):
                ts = str(e.get("timestamp", ""))
                try:
                    ts = datetime.fromisoformat(ts.replace("Z", "+00:00")).strftime("%H:%M:%S")
                except Exception:
                    pass
                code = int(e.get("status_code", 200) or 200)
                _i = I18nManager.instance()
                outcome = (_i.t("outcome.success", "Success") if 200 <= code < 300 else
                           _i.tf("outcome.denied", code=code) if code in (401, 403) else
                           _i.tf("outcome.rate_limited", code=code) if code == 429 else
                           _i.tf("outcome.http", code=code))
                self._audit_rows.append({
                    "ts": ts,
                    "user": str(e.get("user", "")),
                    "role": str(e.get("role", "")),
                    "action": str(e.get("action", "")),
                    "resource": str(e.get("resource", "")),
                    "outcome": outcome,
                })
        elif resp.status_code in (401, 403):
            self.forbidden_banner.setText(f"403 Forbidden: API returned HTTP {resp.status_code} for the current role.")

    def _assigned_projects_for_current_user(self) -> FrozenSet[str]:
        for u in self._users:
            if u["username"] == self.current_user:
                return u["projects"]  # type: ignore[return-value]
        return frozenset({"PROJ-A"}) if self.current_role == "analyst" else frozenset()

    def check_permission(self, required_role: str, action: str, target: str) -> bool:
        """Enforces session, rate limit (429), and role-based permission (403)."""
        if not self.session_active:
            self._show_alert("401 Unauthorized: Session revoked or expired. Please sign in.", "fail")
            self.record_audit(action, target, "Denied (401)")
            return False
        if not self._limiter.allow():
            self._show_alert("429 Too Many Requests: Rate limit exceeded. Wait 10 seconds and retry.", "warn")
            self.record_audit(action, target, "Rate Limited (429)")
            return False
        if required_role == "admin":
            allowed, _ = has_role_permission(self.current_role, "view_audit_logs" if "audit" in action else "manage_users")
            if not allowed:
                self._show_alert(f"403 Forbidden: Role '{ROLE_LABELS.get(self.current_role, self.current_role)}' cannot perform '{action}'.", "fail")
                self.record_audit(action, target, "Denied (403)")
                return False
        allowed, _ = has_role_permission(self.current_role, action)
        if not allowed and required_role != "admin":
            self._show_alert(f"403 Forbidden: Role '{ROLE_LABELS.get(self.current_role, self.current_role)}' cannot perform '{action}'.", "fail")
            self.record_audit(action, target, "Denied (403)")
            return False
        return True

    def _attempt_login(self, role: str) -> bool:
        uname = "analyst" if role == "analyst" else ("admin" if role == "admin" else "student")
        self.user_input.setText(uname)
        pwd = self.pass_input.text()
        if not pwd:
            self._show_alert("Validation Error: Enter the password configured in .env.", "fail")
            return False
        resp = self._api_request("POST", "/auth/login", json={"username": uname, "password": pwd})
        if resp is None:
            return False
        if resp.status_code != 200:
            if resp.status_code == 401:
                self._show_alert(
                    f"401 Unauthorized: login failed for '{uname}'. Check the credentials in .env "
                    "over HTTP; no password or token is shown here.", "fail")
            elif resp.status_code == 429:
                self._show_alert("429 Too Many Requests: login rate limit exceeded. Wait for the Retry-After window.", "warn")
            else:
                self._show_alert(f"Login failed with HTTP {resp.status_code}: {resp.text[:200]}", "fail")
            return False
        body = resp.json()
        self._token = str(body.get("access_token", ""))
        user = body.get("user", {})
        self.current_user = str(user.get("username", uname))
        self.current_role = str(user.get("role", role))
        self.session_active = True
        self.session_badge.setText("Session Active (JWT)")
        self.session_badge.setStyleSheet(get_semantic_badge_style("pass"))
        self.role_changed.emit(self.current_user, self.current_role)
        self.pass_input.clear()
        if self.current_role != "admin":
            # Demonstrate the real role check: this GET must return 403.
            r_audit = self._api_request("GET", "/api/audit-logs", params={"limit": 5})
            if r_audit is not None and r_audit.status_code == 403:
                self.forbidden_banner.setText(I18nManager.instance().t("err.403"))
                self.alert_event.emit("fail", "403")
        self._show_alert(
            f"Signed in as {self.current_user} ({ROLE_LABELS.get(self.current_role, self.current_role)}) via POST /auth/login; "
            "JWT held in memory only.", "pass")
        self._refresh_views()
        return True

    def _revoke_session(self) -> None:
        self._token = None
        self.current_user = ""
        self.current_role = ""
        self.session_active = False
        self.session_badge.setText("Signed out (401)")
        self.session_badge.setStyleSheet(get_semantic_badge_style("fail"))
        self._show_alert("Session revoked. Protected API operations now return 401 Unauthorized.", "warn")
        self.role_changed.emit("", "")
        self._refresh_views()

    def _test_resource_access(self) -> None:
        if not self.session_active:
            self._show_alert("401 Unauthorized: Please sign in first.", "fail")
            return
        idx = self.resource_combo.currentIndex()
        if 0 <= idx < len(SAMPLE_RESOURCES):
            res = SAMPLE_RESOURCES[idx]
            ok, msg = can_access_capture(self.current_user, self.current_role, self._assigned_projects_for_current_user(), res)
            self._show_alert(msg, "pass" if ok else "fail")
            self.record_audit("Access capture", res.capture_id, "Success" if ok else "Denied (403)")

    def _create_user(self) -> None:
        uname = self.new_user_edit.text().strip()
        pwd = self.new_pass_edit.text()
        role_key = str(self.new_role_combo.currentData())
        if not uname or len(pwd) < 8:
            self._show_alert("Validation Error: Enter a username and a temporary password of at least 8 characters.", "fail")
            return
        resp = self._api_request("POST", "/api/admin/users",
                                 json={"username": uname, "password": pwd, "role": role_key})
        if resp is None:
            return
        if resp.status_code == 201:
            self.new_user_edit.clear()
            self.new_pass_edit.clear()
            self._show_alert(f"Created user '{uname}' with role '{role_key}' via the protected API.", "pass")
        elif resp.status_code == 403:
            self._show_alert("403 Forbidden: Only the admin role may create users.", "fail")
        else:
            self._show_alert(f"Create user failed (HTTP {resp.status_code}): {resp.text[:200]}", "fail")
        self._fetch_users()
        self._fetch_audit()
        self._refresh_views()

    def _toggle_user_active(self) -> None:
        row = self.user_table.currentRow()
        if not (0 <= row < len(self._users)):
            self._show_alert("Select a user first.", "warn")
            return
        uname = str(self._users[row].get("username", ""))
        active = not bool(self._users[row].get("active", True))
        resp = self._api_request("POST", f"/api/admin/users/{uname}/active", json={"active": active})
        if resp is None:
            return
        if resp.status_code == 403:
            self._show_alert("403 Forbidden: Only the admin role may change user status.", "fail")
        elif resp.status_code == 200:
            self._show_alert(f"{uname} is now {'active' if active else 'deactivated'} (API).", "pass")
        else:
            self._show_alert(f"User update failed (HTTP {resp.status_code}): {resp.text[:200]}", "fail")
        self._fetch_users()
        self._fetch_audit()
        self._refresh_views()

    def _test_rate_limit(self) -> None:
        statuses: List[int] = []
        last_body = ""
        # The login endpoint is rate-limited in the real API (5/min in .env).
        for _ in range(6):
            resp = self._api_request("POST", "/auth/login", json={"username": "analyst", "password": "__rate_limit_probe__"})
            if resp is None:
                return
            statuses.append(resp.status_code)
            last_body = resp.text[:160]
            if resp.status_code == 429:
                break
        if 429 in statuses:
            self._show_alert(
                f"429 Too Many Requests from the real POST /auth/login rate limiter (statuses={statuses}). "
                "The app remains stable; Retry-After is returned by the API.", "warn")
        else:
            self._show_alert(
                f"Rate-limit probe completed; HTTP statuses={statuses}. "
                f"The configured window may still have capacity (last response: {last_body}).", "warn")
        if self.current_role == "admin":
            self._fetch_audit()
            self._refresh_views()

    def record_audit(self, action: str, resource: str, outcome: str = "Success") -> None:
        """Writes a real audit entry for UI actions that do not call an API endpoint."""
        status_code = 403 if "403" in outcome else (429 if "429" in outcome else (401 if "401" in outcome else 200))
        try:
            from phase2.security.audit_log import AuditLogger

            logger = getattr(self, "_audit_logger", None)
            if logger is None:
                logger = AuditLogger(self._audit_log_path)
                self._audit_logger = logger
            logger.record(
                user=self.current_user or "anonymous",
                role=self.current_role or "unauthenticated",
                action=action,
                resource=resource,
                status_code=status_code,
            )
        except Exception as exc:
            self._show_alert(f"Audit write failed: {type(exc).__name__}", "warn")
            return
        if self.current_role == "admin":
            self._fetch_audit()
            self._refresh_views()

    def _refresh_views(self) -> None:
        i = I18nManager.instance()
        is_admin = self.current_role == "admin"
        can_audit = is_admin
        self.role_badge.setText((f"{i.text(ROLE_LABELS.get(self.current_role, self.current_role))} {i.t('view', 'View')}"
                                 if self.current_role else i.t("view.signed_out", "Signed out")))
        self.role_badge.setStyleSheet(get_semantic_badge_style("pass" if can_audit else "neutral"))

        self.admin_card.setVisible(is_admin)
        self.forbidden_banner.setVisible(not can_audit)
        self.audit_table.setVisible(can_audit)

        if is_admin:
            self._fetch_users()
            self._fetch_audit()
            self.user_table.setRowCount(len(self._users))
            for r, u in enumerate(self._users):
                self.user_table.setItem(r, 0, QTableWidgetItem(str(u.get("username", ""))))
                self.user_table.setItem(r, 1, QTableWidgetItem(i.text(ROLE_LABELS.get(str(u.get("role", "")), str(u.get("role", ""))))))
                self.user_table.setItem(r, 2, QTableWidgetItem("PROJ-A" if u.get("role") == "analyst" else i.t("all", "All")))
                self.user_table.setItem(r, 3, QTableWidgetItem(i.t("status.active", "Active") if u.get("active", True) else i.t("status.deactivated", "Deactivated")))

        if can_audit:
            self.audit_table.setRowCount(len(self._audit_rows))
            for r, entry in enumerate(self._audit_rows):
                for c, key in enumerate(["ts", "user", "role", "action", "resource", "outcome"]):
                    it = QTableWidgetItem(entry[key])
                    if c in (0, 2, 5):
                        it.setTextAlignment(Qt.AlignCenter)
                    self.audit_table.setItem(r, c, it)
        else:
            self.audit_table.setRowCount(0)
