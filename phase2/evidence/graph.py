"""
Evidence Graph Engine.

Records a directed acyclic provenance graph (DAG) linking observations,
hypotheses, experiments, results, validation checks, and final verdicts
for defensible analyst reporting (R3) and explainability.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set
import json


VALID_NODE_TYPES: Set[str] = {
    "OBSERVATION",
    "HYPOTHESIS",
    "EXPERIMENT",
    "RESULT",
    "VALIDATION",
    "VERDICT",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class EvidenceNode:
    node_id: str
    node_type: str
    label: str
    data: Dict[str, Any] = field(default_factory=dict)
    timestamp_utc: str = field(default_factory=_utc_now)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceEdge:
    source_id: str
    target_id: str
    relation: str
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EvidenceGraph:
    """Directed provenance graph for a single signal analysis."""

    def __init__(self, analysis_id: str) -> None:
        self.analysis_id = str(analysis_id)
        self.nodes: Dict[str, EvidenceNode] = {}
        self.edges: List[EvidenceEdge] = []
        self._counter: int = 0

    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}_{self._counter:03d}"

    def add_node(self, node_type: str, label: str, data: Optional[Dict[str, Any]] = None, node_id: Optional[str] = None) -> str:
        ntype = str(node_type).upper()
        if ntype not in VALID_NODE_TYPES:
            raise ValueError(f"Unsupported EvidenceNode type: {node_type}")
        nid = node_id or self._next_id(ntype.lower()[:3])
        self.nodes[nid] = EvidenceNode(node_id=nid, node_type=ntype, label=str(label), data=dict(data or {}))
        return nid

    def link(self, source_id: str, target_id: str, relation: str, note: str = "") -> None:
        if source_id not in self.nodes or target_id not in self.nodes:
            raise KeyError(f"Both nodes must exist before linking: {source_id} -> {target_id}")
        if source_id == target_id:
            raise ValueError("Self-loop not allowed in EvidenceGraph DAG")
        self.edges.append(EvidenceEdge(source_id=source_id, target_id=target_id, relation=str(relation), note=str(note)))

    def add_observation(self, label: str, data: Dict[str, Any]) -> str:
        return self.add_node("OBSERVATION", label, data)

    def add_hypothesis(self, label: str, data: Dict[str, Any], supported_by: Optional[List[str]] = None) -> str:
        hid = self.add_node("HYPOTHESIS", label, data)
        for obs_id in supported_by or []:
            self.link(obs_id, hid, "SUPPORTS")
        return hid

    def add_experiment(self, hypothesis_id: str, label: str, data: Dict[str, Any]) -> str:
        eid = self.add_node("EXPERIMENT", label, data)
        self.link(hypothesis_id, eid, "TESTED_BY")
        return eid

    def add_result(self, experiment_id: str, label: str, data: Dict[str, Any]) -> str:
        rid = self.add_node("RESULT", label, data)
        self.link(experiment_id, rid, "PRODUCED")
        return rid

    def add_validation(self, result_id: str, label: str, data: Dict[str, Any]) -> str:
        vid = self.add_node("VALIDATION", label, data)
        self.link(result_id, vid, "VALIDATED_BY")
        return vid

    def add_verdict(self, validation_id: str, accepted: bool, label: str, reason: str, data: Optional[Dict[str, Any]] = None) -> str:
        payload = dict(data or {})
        payload["accepted"] = bool(accepted)
        payload["reason"] = str(reason)
        verdict_id = self.add_node("VERDICT", label, payload)
        self.link(validation_id, verdict_id, "LED_TO" if accepted else "REJECTED_BECAUSE", note=reason)
        return verdict_id

    def is_acyclic(self) -> bool:
        """Kahn's topological check confirming the EvidenceGraph is a valid DAG."""
        indeg: Dict[str, int] = {nid: 0 for nid in self.nodes}
        adj: Dict[str, List[str]] = {nid: [] for nid in self.nodes}
        for e in self.edges:
            adj[e.source_id].append(e.target_id)
            indeg[e.target_id] += 1
        q = [nid for nid, d in indeg.items() if d == 0]
        visited = 0
        while q:
            cur = q.pop()
            visited += 1
            for nxt in adj[cur]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    q.append(nxt)
        return visited == len(self.nodes)

    def summarize_decisions(self) -> Dict[str, Any]:
        """Returns accepted and rejected verdicts with reasons for R3 Analyst Reports."""
        accepted: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []
        for n in self.nodes.values():
            if n.node_type == "VERDICT":
                entry = {"label": n.label, "reason": n.data.get("reason", ""), "data": n.data}
                if n.data.get("accepted"):
                    accepted.append(entry)
                else:
                    rejected.append(entry)
        return {
            "analysis_id": self.analysis_id,
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "acyclic": self.is_acyclic(),
            "accepted": accepted,
            "rejected": rejected,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "analysis_id": self.analysis_id,
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": [e.to_dict() for e in self.edges],
            "summary": self.summarize_decisions(),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


class EvidenceGraphEngine:
    """Factory and helper for constructing EvidenceGraphs from investigation & experiments."""

    def create_graph(self, analysis_id: str) -> EvidenceGraph:
        return EvidenceGraph(analysis_id=analysis_id)
