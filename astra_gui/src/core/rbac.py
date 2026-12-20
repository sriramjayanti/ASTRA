"""
ASTRA Role-Based & Resource-Level Access Control (RBAC) Specification.
Supports ONLY the two Phase-2 roles: 'analyst' (RF Analyst) and 'admin' (Administrator).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Tuple


ALL_ROLES: Tuple[str, ...] = ("analyst", "admin")

ROLE_LABELS: Dict[str, str] = {
    "analyst": "Analyst",
    "admin": "Admin",
}

ACTIONS: Tuple[str, ...] = (
    "capture_rf",
    "upload_captures",
    "analyze_rf",
    "view_payload",
    "generate_reports",
    "run_benchmarks",
    "manage_users",
    "configure_sdr",
    "view_audit_logs",
    "modify_audit_history",
)

# Permission levels: "allow", "assigned", "limited", "deny"
PERMISSION_MATRIX: Dict[str, Dict[str, str]] = {
    "analyst": {
        "capture_rf": "allow",
        "upload_captures": "allow",
        "analyze_rf": "allow",
        "view_payload": "assigned",
        "generate_reports": "allow",
        "run_benchmarks": "allow",
        "manage_users": "deny",
        "configure_sdr": "limited",
        "view_audit_logs": "deny",
        "modify_audit_history": "deny",
    },
    "admin": {
        "capture_rf": "assigned",
        "upload_captures": "allow",
        "analyze_rf": "assigned",
        "view_payload": "assigned",
        "generate_reports": "assigned",
        "run_benchmarks": "allow",
        "manage_users": "allow",
        "configure_sdr": "allow",
        "view_audit_logs": "allow",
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
    CaptureResource("CAP-001", "analyst", "PROJ-A", "Restricted", "Assigned 433 MHz Telemetry (PROJ-A)"),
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
    if resource.owner == username or resource.project_id in assigned_projects:
        return True, f"Access permitted to {resource.capture_id} ({resource.project_id})."
    return False, f"403 Forbidden: User '{username}' is not assigned to {resource.capture_id} ({resource.project_id})."
