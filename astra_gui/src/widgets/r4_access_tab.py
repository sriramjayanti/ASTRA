"""
R4 — Role-Based Access, Protection, Admin Dashboard & Audit Log.
Supports Phase-2 roles (admin, analyst, student) + extensible 7-role matrix,
resource-level capture authorization, hashed credentials (.env), rate limiting (429),
403 Forbidden enforcement, and immutable admin-only audit log.
"""

from __future__ import annotations

import hashlib
import os
import time
from datetime import datetime
from typing import Dict, FrozenSet, List, Optional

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

try:
    import bcrypt  # type: ignore
    _HAS_BCRYPT = True
except Exception:
    _HAS_BCRYPT = False


def _hash_secret(plain: str) -> str:
    if _HAS_BCRYPT:
        return bcrypt.hashpw(plain.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
    salt = os.environ.get("ASTRA_AUTH_SALT", "astra_phase2_salt").encode("utf-8")
    return "pbkdf2$" + hashlib.pbkdf2_hmac("sha256", plain.encode("utf-8"), salt, 10000).hex()


def _verify_secret(plain: str, hashed: str) -> bool:
    if not plain or not hashed:
        return False
    if hashed.startswith("$2") and _HAS_BCRYPT:
        return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))
    if hashed.startswith("pbkdf2$"):
        salt = os.environ.get("ASTRA_AUTH_SALT", "astra_phase2_salt").encode("utf-8")
        cand = "pbkdf2$" + hashlib.pbkdf2_hmac("sha256", plain.encode("utf-8"), salt, 10000).hex()
        return cand == hashed
    return False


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
    """R4: Role-Based Access, Admin Dashboard, Resource Protection & Audit Log."""

    role_changed = Signal(str, str)  # (username, role)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.current_user = "analyst01"
        self.current_role = "analyst"
        self.session_active = True
        self._limiter = SlidingWindowRateLimiter(max_calls=5, window_seconds=10.0)

        self._role_hashes: Dict[str, str] = {
            "analyst": os.environ.get("ASTRA_ANALYST_HASH") or _hash_secret(os.environ.get("ASTRA_ANALYST_PASS", "analyst123")),
            "admin": os.environ.get("ASTRA_ADMIN_HASH") or _hash_secret(os.environ.get("ASTRA_ADMIN_PASS", "admin123")),
            "student": os.environ.get("ASTRA_STUDENT_HASH") or _hash_secret(os.environ.get("ASTRA_STUDENT_PASS", "student123")),
        }

        self._users: List[Dict[str, object]] = [
            {"username": "analyst01", "role": "analyst", "projects": frozenset({"PROJ-A"}), "active": True},
            {"username": "analyst02", "role": "analyst", "projects": frozenset({"PROJ-B"}), "active": True},
            {"username": "admin01", "role": "admin", "projects": frozenset({"PROJ-A"}), "active": True},
            {"username": "student01", "role": "student", "projects": frozenset({"SANDBOX"}), "active": True},
        ]

        self._audit_rows: List[Dict[str, str]] = [
            {"ts": "18:05:10", "user": "analyst01", "role": "analyst", "action": "Upload capture", "resource": "CAP-001", "outcome": "Success"},
            {"ts": "18:06:22", "user": "analyst01", "role": "analyst", "action": "Analyze signal", "resource": "CAP-001", "outcome": "Success"},
            {"ts": "18:08:05", "user": "analyst01", "role": "analyst", "action": "Manage users", "resource": "Users", "outcome": "Denied (403)"},
            {"ts": "18:09:14", "user": "admin01", "role": "admin", "action": "Verified policy", "resource": "RBAC", "outcome": "Success"},
        ]

        self._build_ui()
        self._refresh_views()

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
        self.session_badge = make_badge("Session Active", "pass")
        login_card, login_lay = make_card("Authentication & Session", self.session_badge)
        in_row = QHBoxLayout()
        in_row.setSpacing(8)
        self.user_input = QLineEdit("analyst01")
        self.user_input.setPlaceholderText("Username (analyst01 / admin01 / student01)")
        in_row.addWidget(self.user_input, 1)

        self.pass_input = QLineEdit()
        self.pass_input.setEchoMode(QLineEdit.Password)
        self.pass_input.setPlaceholderText("Password (empty/wrong -> 403)")
        in_row.addWidget(self.pass_input, 1)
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
            ("Hashing", "bcrypt / PBKDF2 (.env)"),
            ("AuthZ Layers", "Role + Resource Scope"),
            ("Rate Limit", "5 req / 10s (HTTP 429)"),
            ("Audit Log", "Admin/Auditor Read-Only"),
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
        self.role_badge = make_badge("Analyst View", "neutral")
        audit_card, audit_lay = make_card("Audit Log (Admin / Auditor Only — Payloads & Secrets Excluded)", self.role_badge)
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

    def _show_alert(self, msg: str, kind: str = "warn") -> None:
        styles = {
            "pass": "background-color: #E6F4EA; color: #2E6F40; border: 1px solid #C5E2CE;",
            "warn": "background-color: #FEF7E0; color: #8A6116; border: 1px solid #F3E2AE;",
            "fail": "background-color: #FCE8E6; color: #9A3B36; border: 1px solid #F2CFCB;",
        }
        self.alert_banner.setText(msg)
        self.alert_banner.setStyleSheet(styles.get(kind, styles["warn"]) + " border-radius: 8px; padding: 10px;")
        self.alert_banner.setVisible(True)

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
        if not self._limiter.allow():
            self._show_alert("429 Too Many Requests: Login rate limit exceeded. Wait 10 seconds.", "warn")
            self.record_audit("Login", "/auth/login", "Rate Limited (429)")
            return False

        uname = self.user_input.text().strip()
        if not uname or len(uname) > 64:
            self._show_alert("Validation Error: Enter a valid username (1–64 chars).", "fail")
            return False

        # Check deactivated account
        for u in self._users:
            if u["username"] == uname and not u["active"]:
                self._show_alert(f"403 Forbidden: Account '{uname}' is deactivated.", "fail")
                self.record_audit("Login", uname, "Denied (Deactivated)")
                return False

        pwd = self.pass_input.text()
        if not _verify_secret(pwd, self._role_hashes[role]):
            self._show_alert(
                f"403 Forbidden: Unauthorized login attempt for '{uname}' ({role}). Invalid or missing credentials.",
                "fail",
            )
            self.record_audit(f"Login ({role})", uname, "Denied (403)")
            return False

        self.current_user = uname
        self.current_role = role
        self.session_active = True
        self.session_badge.setText("Session Active")
        self.session_badge.setStyleSheet(get_semantic_badge_style("pass"))
        self.role_changed.emit(uname, role)
        self.record_audit(f"Signed in ({role})", "session", "Success")
        self._show_alert(f"Signed in as {uname} ({ROLE_LABELS.get(role, role)}).", "pass")
        self._refresh_views()
        return True

    def _revoke_session(self) -> None:
        self.session_active = False
        self.session_badge.setText("Revoked (401)")
        self.session_badge.setStyleSheet(get_semantic_badge_style("fail"))
        self._show_alert("Session revoked. Protected operations will return 401 Unauthorized until sign-in.", "warn")
        self.record_audit("Revoked session", "session", "Success")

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
        if not self.check_permission("admin", "manage_users", "Users"):
            return
        uname = self.new_user_edit.text().strip()
        if not uname or any(u["username"] == uname for u in self._users):
            self._show_alert("Validation Error: Enter a unique non-empty username.", "fail")
            return
        role_key = str(self.new_role_combo.currentData())
        self._users.append({"username": uname, "role": role_key, "projects": frozenset({"PROJ-A"}), "active": True})
        self.new_user_edit.clear()
        self.record_audit("Create user", uname, "Success")
        self._show_alert(f"Created user '{uname}' with role '{ROLE_LABELS.get(role_key, role_key)}'.", "pass")
        self._refresh_views()

    def _toggle_user_active(self) -> None:
        if not self.check_permission("admin", "manage_users", "Users"):
            return
        row = self.user_table.currentRow()
        if 0 <= row < len(self._users):
            u = self._users[row]
            u["active"] = not bool(u["active"])
            state_str = "Active" if u["active"] else "Deactivated"
            self.record_audit(f"Set user {state_str}", str(u["username"]), "Success")
            self._refresh_views()

    def _test_rate_limit(self) -> None:
        triggered = False
        for _ in range(6):
            if not self._limiter.allow():
                triggered = True
                break
        if triggered:
            self._show_alert("429 Too Many Requests: API rate limit exceeded. App remains stable.", "warn")
            self.record_audit("Rate limit triggered", "/api/triage", "Rate Limited (429)")

    def record_audit(self, action: str, resource: str, outcome: str = "Success") -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self._audit_rows.insert(0, {
            "ts": ts,
            "user": self.current_user,
            "role": self.current_role,
            "action": action,
            "resource": resource,
            "outcome": outcome,
        })
        try:
            from phase2.security.audit_log import AuditLogger

            if not hasattr(self, "_audit_logger"):
                self._audit_logger = AuditLogger()
            status_code = 403 if "403" in outcome else (429 if "429" in outcome else (401 if "401" in outcome else 200))
            self._audit_logger.record(
                user=self.current_user,
                role=self.current_role,
                action=action,
                resource=resource,
                status_code=status_code,
            )
        except Exception:
            pass
        if self.current_role in ("admin", "auditor"):
            self._refresh_views()

    def _refresh_views(self) -> None:
        is_admin = self.current_role == "admin"
        can_audit = self.current_role in ("admin", "auditor")
        self.role_badge.setText(f"{ROLE_LABELS.get(self.current_role, self.current_role)} View")
        self.role_badge.setStyleSheet(get_semantic_badge_style("pass" if can_audit else "neutral"))

        self.admin_card.setVisible(is_admin)
        self.forbidden_banner.setVisible(not can_audit)
        self.audit_table.setVisible(can_audit)

        if is_admin:
            self.user_table.setRowCount(len(self._users))
            for r, u in enumerate(self._users):
                self.user_table.setItem(r, 0, QTableWidgetItem(str(u["username"])))
                self.user_table.setItem(r, 1, QTableWidgetItem(ROLE_LABELS.get(str(u["role"]), str(u["role"]))))
                projs = ", ".join(sorted(u["projects"]))  # type: ignore[arg-type]
                self.user_table.setItem(r, 2, QTableWidgetItem(projs))
                self.user_table.setItem(r, 3, QTableWidgetItem("Active" if u["active"] else "Deactivated"))

        if can_audit:
            self.audit_table.setRowCount(len(self._audit_rows))
            for r, entry in enumerate(self._audit_rows):
                for c, key in enumerate(["ts", "user", "role", "action", "resource", "outcome"]):
                    it = QTableWidgetItem(entry[key])
                    if c in (0, 2, 5):
                        it.setTextAlignment(Qt.AlignCenter)
                    self.audit_table.setItem(r, c, it)
