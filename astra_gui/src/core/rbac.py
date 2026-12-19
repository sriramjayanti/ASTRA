"""
ASTRA Role-Based & Resource-Level Access Control (RBAC) Specification.
Implements Phase-2 roles (admin, analyst, student) and defines the extensible
7-role matrix (operator, senior_analyst, ml_engineer, auditor) without altering backend ML/DSP.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Tuple


ALL_ROLES: Tuple[str, ...] = (
    "admin",
    "analyst",
    "student",
    "operator",
    "senior_analyst",
    "ml_engineer",
    "auditor",
)

ROLE_LABELS: Dict[str, str] = {
    "admin": "Administrator",
    "analyst": "RF Analyst",
    "student": "Student / Viewer",
    "operator": "RF Operator",
    "senior_analyst": "Senior RF Analyst",
    "ml_engineer": "ML Engineer",
    "auditor": "Auditor",
}

ACTIONS: Tuple[str, ...] = (
    "manage_users",
    "configure_sdr",
    "capture_rf",
    "upload_captures",
    "analyze_rf",
    "view_payload",
    "generate_reports",
    "approve_reports",
    "run_benchmarks",
    "deploy_models",
    "view_audit_logs",
    "modify_audit_history",
)

# Permission levels: "allow", "assigned", "limited", "approved_data", "sandbox", "sample", "deny"
PERMISSION_MATRIX: Dict[str, Dict[str, str]] = {
    "admin": {
        "manage_users": "allow",
        "configure_sdr": "allow",
        "capture_rf": "assigned",
        "upload_captures": "allow",
        "analyze_rf": "assigned",
        "view_payload": "assigned",
        "generate_reports": "assigned",
        "approve_reports": "deny",
        "run_benchmarks": "allow",
        "deploy_models": "allow",
        "view_audit_logs": "allow",
        "modify_audit_history": "deny",
    },
    "operator": {
        "manage_users": "deny",
        "configure_sdr": "allow",
        "capture_rf": "allow",
        "upload_captures": "allow",
        "analyze_rf": "limited",
        "view_payload": "deny",
        "generate_reports": "deny",
        "approve_reports": "deny",
        "run_benchmarks": "deny",
        "deploy_models": "deny",
        "view_audit_logs": "deny",
        "modify_audit_history": "deny",
    },
    "analyst": {
        "manage_users": "deny",
        "configure_sdr": "limited",
        "capture_rf": "allow",
        "upload_captures": "allow",
        "analyze_rf": "allow",
        "view_payload": "assigned",
        "generate_reports": "allow",
        "approve_reports": "deny",
        "run_benchmarks": "allow",
        "deploy_models": "deny",
        "view_audit_logs": "deny",
        "modify_audit_history": "deny",
    },
    "senior_analyst": {
        "manage_users": "deny",
        "configure_sdr": "deny",
        "capture_rf": "allow",
        "upload_captures": "allow",
        "analyze_rf": "allow",
        "view_payload": "assigned",
        "generate_reports": "allow",
        "approve_reports": "allow",
        "run_benchmarks": "allow",
        "deploy_models": "deny",
        "view_audit_logs": "deny",
        "modify_audit_history": "deny",
    },
    "ml_engineer": {
        "manage_users": "deny",
        "configure_sdr": "deny",
        "capture_rf": "deny",
        "upload_captures": "approved_data",
        "analyze_rf": "approved_data",
        "view_payload": "approved_data",
        "generate_reports": "approved_data",
        "approve_reports": "deny",
        "run_benchmarks": "allow",
        "deploy_models": "limited",
        "view_audit_logs": "deny",
        "modify_audit_history": "deny",
    },
    "auditor": {
        "manage_users": "deny",
        "configure_sdr": "deny",
        "capture_rf": "deny",
        "upload_captures": "deny",
        "analyze_rf": "deny",
        "view_payload": "deny",
        "generate_reports": "deny",
        "approve_reports": "deny",
        "run_benchmarks": "deny",
        "deploy_models": "deny",
        "view_audit_logs": "allow",
        "modify_audit_history": "deny",
    },
    "student": {
        "manage_users": "deny",
        "configure_sdr": "deny",
        "capture_rf": "deny",
        "upload_captures": "sandbox",
        "analyze_rf": "sandbox",
        "view_payload": "sample",
        "generate_reports": "sample",
        "approve_reports": "deny",
        "run_benchmarks": "sandbox",
        "deploy_models": "deny",
        "view_audit_logs": "deny",
        "modify_audit_history": "deny",
    },
}


@dataclass
class CaptureResource:
    capture_id: str
    owner: str
    project_id: str
    classification: str  # Public, Internal, Restricted, Highly Sensitive
    label: str


SAMPLE_RESOURCES: List[CaptureResource] = [
    CaptureResource("SAMPLE-001", "public", "SANDBOX", "Public", "Public Sample BPSK Beacon"),
    CaptureResource("CAP-001", "analyst01", "PROJ-A", "Restricted", "Assigned 433 MHz Telemetry (PROJ-A)"),
    CaptureResource("CAP-002", "analyst02", "PROJ-B", "Restricted", "Private Capture by analyst02 (PROJ-B)"),
]


def has_role_permission(role: str, action: str) -> Tuple[bool, str]:
    """Checks role-level permission. Returns (allowed, policy_level)."""
    perms = PERMISSION_MATRIX.get(role, {})
    level = perms.get(action, "deny")
    return (level != "deny"), level


def can_access_capture(
    username: str,
    role: str,
    assigned_projects: FrozenSet[str],
    resource: CaptureResource,
) -> Tuple[bool, str]:
    """Enforces resource-level authorization (prevents cross-analyst / unassigned access)."""
    if resource.classification == "Public":
        return True, "Public sample access permitted."
    if role in ("student", "auditor"):
        return False, f"403 Forbidden: Role '{ROLE_LABELS.get(role, role)}' cannot access {resource.classification} capture {resource.capture_id}."
    if resource.owner == username or resource.project_id in assigned_projects:
        return True, f"Access permitted to {resource.capture_id} ({resource.project_id})."
    return False, f"403 Forbidden: User '{username}' is not assigned to {resource.capture_id} ({resource.project_id})."
