"""Technical Evidence tab: consolidated requirement table, artifact tree, provenance & integrity."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import tokens as T
from .common import (
    ArtifactPreviewDialog,
    Banner,
    Card,
    EvidenceInspectDialog,
    KeyValueGrid,
    StatTile,
    StatusBadge,
    fmt_hz,
    fmt_int,
    fmt_timestamp,
    make_button,
    open_folder_for,
    open_path_external,
    resolve_path,
    scroll_page,
)
from .loaders import (
    ARTIFACT_DIR,
    REPO_ROOT,
    collect_evidence_tree,
    discover_extras,
    relpath,
)

_COL_ID, _COL_REQ, _COL_TARGET, _COL_ACTUAL, _COL_STATUS, _COL_TS, _COL_EVID, _COL_BTN = range(8)


def _set_text_cell(tbl: QTableWidget, row: int, col: int, text: Any, color: str = T.TEXT,
                   bold: bool = False, align: Optional[Qt.AlignmentFlag] = None):
    item = QTableWidgetItem("—" if text in (None, "") else str(text))
    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
    item.setForeground(_brush(color))
    if bold:
        font = item.font()
        font.setBold(True)
        item.setFont(font)
    if align is not None:
        item.setTextAlignment(int(align))
    item.setToolTip(str(text) if text not in (None, "") else "")
    tbl.setItem(row, col, item)


def _brush(hex_color: str):
    from PySide6.QtGui import QBrush, QColor

    return QBrush(QColor(hex_color))


class EvidenceView(QWidget):
    """Consolidated evidence: 8-check table, artifact browser, provenance + integrity."""

    refresh_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("MentorPage")
        self._book: Dict[str, Any] = {}
        self._r1: Dict[str, Any] = {}
        self._r2: Dict[str, Any] = {}
        self._extras: Dict[str, Any] = {}
        self._current_req_id: Optional[str] = None
        self._selected_path: Optional[Path] = None
        self._selected_is_dir: bool = False
        self._tree_nodes: Dict[int, Dict[str, Any]] = {}
        self._build_ui()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.scroll, self.page, self.layout = scroll_page()
        outer.addWidget(self.scroll)

        # Intro + refresh
        intro = Card("TECHNICAL EVIDENCE", "Consolidated requirement table · artifact browser · provenance & blind-integrity audit")
        self.status_banner = Banner("Loading evidence inventory…", kind="info")
        self.status_banner.add_button("REFRESH EVIDENCE", "MiniBtn").clicked.connect(self.refresh_requested.emit)
        self.status_banner.add_button("OPEN ARTIFACT FOLDER", "MiniBtn").clicked.connect(
            lambda: open_folder_for(ARTIFACT_DIR, self)
        )
        intro.add_widget(self.status_banner)
        self.layout.addWidget(intro)

        # 8-check table
        self.table_card = Card(
            "CONSOLIDATED REQUIREMENT EVIDENCE",
            "Exact eight official checks · target vs actual measured result · working inspect buttons open the real evidence",
        )
        self.req_table = QTableWidget(0, 8)
        self.req_table.setHorizontalHeaderLabels(
            ["ID", "Requirement", "Target", "Actual measured result", "Status", "Timestamp (UTC)", "Evidence", "Inspect"]
        )
        self.req_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.req_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.req_table.setSelectionMode(QTableWidget.SingleSelection)
        self.req_table.setAlternatingRowColors(True)
        self.req_table.setWordWrap(True)
        self.req_table.verticalHeader().setVisible(False)
        self.req_table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.req_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        hh = self.req_table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.Interactive)
        hh.setStretchLastSection(False)
        for col, width in [
            (_COL_ID, 54), (_COL_REQ, 168), (_COL_TARGET, 190), (_COL_ACTUAL, 250),
            (_COL_STATUS, 112), (_COL_TS, 126), (_COL_EVID, 190), (_COL_BTN, 148),
        ]:
            self.req_table.setColumnWidth(col, width)
        self.req_table.itemSelectionChanged.connect(self._on_req_row_selected)
        self.table_card.add_widget(self.req_table)
        self.layout.addWidget(self.table_card)

        # Selected requirement detail
        self.detail_card = Card("SELECTED CHECK — EVIDENCE DETAILS", "Click any row in the table above")
        self.detail_body = QWidget()
        self.detail_layout = QVBoxLayout(self.detail_body)
        self.detail_layout.setContentsMargins(0, 0, 0, 0)
        self.detail_layout.setSpacing(8)
        self.detail_card.add_widget(self.detail_body)
        self.layout.addWidget(self.detail_card)

        # Artifact browser
        self.tree_card = Card(
            "ARTIFACT TREE & PATHS",
            "Real files on disk · select an artifact to preview/open · JSON, CSV and PNG evidence are rendered in-app",
        )
        tree_top = QHBoxLayout()
        tree_top.setSpacing(8)
        self.tree_path = QLabel("No artifact selected")
        self.tree_path.setObjectName("Muted")
        self.tree_path.setWordWrap(True)
        self.tree_path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        tree_top.addWidget(self.tree_path, 1)
        self.btn_tree_preview = make_button("PREVIEW / OPEN", "MiniBtn")
        self.btn_tree_preview.setEnabled(False)
        self.btn_tree_preview.clicked.connect(self._preview_selected)
        tree_top.addWidget(self.btn_tree_preview)
        self.btn_tree_ext = make_button("OPEN EXTERNALLY", "MiniBtn")
        self.btn_tree_ext.setEnabled(False)
        self.btn_tree_ext.clicked.connect(self._open_selected_external)
        tree_top.addWidget(self.btn_tree_ext)
        self.btn_tree_folder = make_button("OPEN FOLDER", "MiniBtn")
        self.btn_tree_folder.setEnabled(False)
        self.btn_tree_folder.clicked.connect(self._open_selected_folder)
        tree_top.addWidget(self.btn_tree_folder)
        self.tree_card.add_layout(tree_top)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(["Artifact", "Size", "Modified (UTC)"])
        self.tree.setAlternatingRowColors(True)
        self.tree.setMinimumHeight(360)
        self.tree.setMaximumHeight(460)
        self.tree.setUniformRowHeights(True)
        self.tree.setColumnWidth(0, 560)
        self.tree.setColumnWidth(1, 100)
        self.tree.setColumnWidth(2, 190)
        self.tree.itemSelectionChanged.connect(self._on_tree_selected)
        self.tree.itemDoubleClicked.connect(self._on_tree_double_clicked)
        self.tree_card.add_widget(self.tree)

        self.tree_empty_banner = Banner(
            "No artifact files found yet under outputs/mentor_demo, docs/mentor_demo, recordings/ota or phase2/mentor_demo.",
            kind="warn",
        )
        self.tree_card.add_widget(self.tree_empty_banner)
        self.layout.addWidget(self.tree_card)

        # Provenance + integrity
        self.prov_card = Card(
            "BENCHMARK PROVENANCE & BLIND-INTEGRITY AUDIT",
            "R2 reproducibility metadata, checkpoint hashes, dataset/config hashes, environment and oracle-leak audit",
        )
        self.prov_body = QWidget()
        self.prov_layout = QVBoxLayout(self.prov_body)
        self.prov_layout.setContentsMargins(0, 0, 0, 0)
        self.prov_layout.setSpacing(10)
        self.prov_card.add_widget(self.prov_body)
        self.layout.addWidget(self.prov_card)

        self.layout.addStretch(1)

    # ------------------------------------------------------------------ data
    def set_data(self, book: Dict[str, Any], r1: Optional[Dict[str, Any]] = None,
                 r2: Optional[Dict[str, Any]] = None, extras: Optional[Dict[str, Any]] = None) -> None:
        self._book = book or {}
        self._r1 = r1 or {}
        self._r2 = r2 or {}
        self._extras = extras if extras is not None else discover_extras()
        self._populate_requirements()
        self._populate_tree()
        self._populate_provenance()

    def _populate_requirements(self) -> None:
        requirements = self._book.get("requirements") or []
        self.req_table.setRowCount(len(requirements))
        self._inspect_buttons: Dict[str, QPushButton] = {}
        summary = self._book.get("summary") or {}
        for row, req in enumerate(requirements):
            rid = str(req.get("id", ""))
            _set_text_cell(self.req_table, row, _COL_ID, rid, T.CYAN, bold=True)
            _set_text_cell(self.req_table, row, _COL_REQ, req.get("official_requirement") or req.get("title", "—"), T.TEXT, bold=True)
            _set_text_cell(self.req_table, row, _COL_TARGET, req.get("target", "—"), T.TEXT_SECONDARY)
            _set_text_cell(self.req_table, row, _COL_ACTUAL, req.get("measured", "—"), T.TEXT)
            status = str(req.get("status", "NOT TESTED"))
            badge_holder = QWidget()
            hl = QHBoxLayout(badge_holder)
            hl.setContentsMargins(4, 2, 4, 2)
            hl.addWidget(StatusBadge(status))
            hl.addStretch(1)
            self.req_table.setCellWidget(row, _COL_STATUS, badge_holder)
            _set_text_cell(self.req_table, row, _COL_TS, fmt_timestamp(req.get("timestamp_utc")), T.TEXT_SECONDARY)
            _set_text_cell(self.req_table, row, _COL_EVID, req.get("evidence_summary", "—"), T.TEXT_SECONDARY)
            btn = make_button("INSPECT EVIDENCE", "MiniBtn")
            btn.setToolTip("Open the actual supporting detail/artifact for this check")
            btn.clicked.connect(lambda _=False, r=rid: self.open_inspect(r))
            holder = QWidget()
            bl = QHBoxLayout(holder)
            bl.setContentsMargins(4, 2, 4, 2)
            bl.addWidget(btn)
            bl.addStretch(1)
            self.req_table.setCellWidget(row, _COL_BTN, holder)
            self._inspect_buttons[rid] = btn
        # Fixed readable widths that fit a 1700px laptop viewport (a horizontal
        # scrollbar appears only on narrower windows).  Do NOT call
        # resizeColumnsToContents() here: the long measured-result strings make
        # Qt compute multi-thousand-pixel columns and push Status/Evidence off-screen.
        for col, width in [
            (_COL_ID, 52), (_COL_REQ, 250), (_COL_TARGET, 190), (_COL_ACTUAL, 380),
            (_COL_STATUS, 104), (_COL_TS, 124), (_COL_EVID, 182), (_COL_BTN, 128),
        ]:
            self.req_table.setColumnWidth(col, width)
        self.req_table.resizeRowsToContents()
        total_h = self.req_table.horizontalHeader().height() + 8
        for r in range(self.req_table.rowCount()):
            total_h += max(44, self.req_table.rowHeight(r))
        self.req_table.setFixedHeight(min(max(total_h, 200), 1500))
        self.req_table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        if self._book.get("source") == "requirements.json":
            self.status_banner.set_kind("ok")
            self.status_banner.set_text(
                "requirements.json loaded (authoritative). Table rows: "
                f"{summary.get('total', len(requirements))} · VERIFIED {summary.get('verified', 0)} · PARTIAL {summary.get('partial', 0)} · "
                f"FAILED {summary.get('failed', 0)} · NOT TESTED {summary.get('not_tested', 0)} · RUNNING {summary.get('running', 0)}. "
                "Every inspect button opens the real artifact or evidence details on disk."
            )
        else:
            self.status_banner.set_kind("warn")
            self.status_banner.set_text(
                "requirements.json has not been generated yet — the eight checks are shown as honest NOT TESTED. "
                "The artifact tree below still lists real files on disk; INSPECT opens any available raw evidence."
            )
        # Select first row
        if requirements:
            self.req_table.selectRow(0)
            self._show_req_detail(requirements[0])
        else:
            self._show_req_detail(None)

    def _on_req_row_selected(self) -> None:
        rows = self.req_table.selectionModel().selectedRows() if self.req_table.selectionModel() else []
        if not rows:
            return
        idx = rows[0].row()
        requirements = self._book.get("requirements") or []
        if 0 <= idx < len(requirements):
            self._show_req_detail(requirements[idx])

    def _show_req_detail(self, req: Optional[Dict[str, Any]]) -> None:
        while self.detail_layout.count():
            item = self.detail_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
            elif item.layout() is not None:
                self._clear_layout(item.layout())
        if req is None:
            self.detail_layout.addWidget(Banner("No requirement rows available.", kind="warn"))
            return
        self._current_req_id = str(req.get("id"))
        top = QHBoxLayout()
        top.setSpacing(10)
        id_lbl = QLabel(str(req.get("id")))
        id_lbl.setStyleSheet(f"color: {T.CYAN}; font-weight: 800; font-size: 12px;")
        top.addWidget(id_lbl)
        title = QLabel(str(req.get("title", "")))
        title.setStyleSheet(f"color: {T.TEXT}; font-weight: 800; font-size: 13px;")
        title.setWordWrap(True)
        top.addWidget(title, 1)
        top.addWidget(StatusBadge(str(req.get("status", "NOT TESTED"))))
        self.detail_layout.addLayout(top)

        grid = KeyValueGrid(
            [
                ("Official requirement", req.get("official_requirement", "—")),
                ("Target", req.get("target", "—")),
                ("Actual measured result", req.get("measured", "—")),
                ("Evidence summary", req.get("evidence_summary", "—")),
                ("Timestamp", fmt_timestamp(req.get("timestamp_utc"))),
            ],
            columns=1,
        )
        self.detail_layout.addWidget(grid)

        paths = req.get("evidence_paths") or []
        if paths:
            paths_lbl = QLabel("Evidence paths: " + "  ·  ".join(str(p) for p in paths[:4]) + ("  …" if len(paths) > 4 else ""))
            paths_lbl.setWordWrap(True)
            paths_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            paths_lbl.setStyleSheet(f"color: {T.TEXT_SECONDARY}; font-family: 'Consolas', monospace; font-size: 10px;")
            self.detail_layout.addWidget(paths_lbl)

        row = QHBoxLayout()
        row.setSpacing(8)
        row.addStretch(1)
        btn_inspect = make_button("INSPECT / VIEW EVIDENCE", "PrimaryBtn")
        btn_inspect.clicked.connect(lambda: self.open_inspect(str(req.get("id"))))
        row.addWidget(btn_inspect)
        primary = None
        inspect = req.get("inspect") or {}
        cand = inspect.get("artifact") or (paths[0] if paths else None)
        if cand:
            rp = resolve_path(cand)
            if rp is not None and rp.exists():
                primary = rp
        btn_open = make_button("OPEN ARTIFACT EXTERNALLY", "GhostBtn")
        btn_open.setEnabled(primary is not None)
        btn_open.clicked.connect(lambda: open_path_external(primary, self) if primary else None)
        row.addWidget(btn_open)
        btn_folder = make_button("OPEN FOLDER", "GhostBtn")
        btn_folder.setEnabled(primary is not None)
        btn_folder.clicked.connect(lambda: open_folder_for(primary, self) if primary else None)
        row.addWidget(btn_folder)
        self.detail_layout.addLayout(row)

    def _clear_layout(self, layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
            elif item.layout() is not None:
                self._clear_layout(item.layout())

    def open_inspect(self, req_id: str) -> None:
        req = (self._book.get("by_id") or {}).get(req_id)
        if req is None:
            for r in self._book.get("requirements") or []:
                if r.get("id") == req_id:
                    req = r
                    break
        if req is None:
            return
        EvidenceInspectDialog(req, parent=self).exec()

    # ----------------------------------------------------------- artifact tree
    def _populate_tree(self) -> None:
        self.tree.clear()
        self._tree_nodes = {}
        roots = collect_evidence_tree()
        file_count = 0

        def add_node(parent, node: Dict[str, Any]) -> QTreeWidgetItem:
            nonlocal file_count
            name = str(node.get("name", ""))
            if node.get("is_dir"):
                item = QTreeWidgetItem([name + "/", "", ""])
            else:
                file_count += 1
                size = node.get("size")
                item = QTreeWidgetItem([name, self._fmt_size(size), fmt_timestamp(node.get("mtime"))])
            item.setData(0, Qt.UserRole, str(node.get("path")))
            item.setData(0, Qt.UserRole + 1, bool(node.get("is_dir")))
            item.setToolTip(0, str(node.get("rel") or node.get("path") or name))
            self._tree_nodes[id(item)] = node
            if parent is not None:
                parent.addChild(item)
            for child in node.get("children", []) or []:
                add_node(item, child)
            return item

        for root in roots:
            item = add_node(None, root)
            self.tree.addTopLevelItem(item)
        self.tree.expandToDepth(1)
        self.tree_empty_banner.setVisible(file_count == 0)
        self.tree_path.setText(
            f"{file_count} artifact file(s) across outputs/mentor_demo, docs/mentor_demo, recordings/ota, phase2/mentor_demo and entrypoint scripts"
            if file_count else "No artifact files found yet."
        )
        self.btn_tree_preview.setEnabled(False)
        self.btn_tree_ext.setEnabled(False)
        self.btn_tree_folder.setEnabled(False)
        self._selected_path = None

    @staticmethod
    def _fmt_size(size: Any) -> str:
        try:
            s = float(size)
        except (TypeError, ValueError):
            return ""
        if s < 1024:
            return f"{int(s)} B"
        if s < 1024 * 1024:
            return f"{s / 1024:.1f} KB"
        return f"{s / (1024 * 1024):.2f} MB"

    def _on_tree_selected(self) -> None:
        items = self.tree.selectedItems()
        if not items:
            return
        item = items[0]
        raw_path = item.data(0, Qt.UserRole)
        is_dir = bool(item.data(0, Qt.UserRole + 1))
        self._selected_path = Path(str(raw_path)) if raw_path else None
        self._selected_is_dir = is_dir
        if self._selected_path is not None:
            self.tree_path.setText(str(self._selected_path))
            exists = self._selected_path.exists()
            self.btn_tree_preview.setEnabled(exists)
            self.btn_tree_ext.setEnabled(exists)
            self.btn_tree_folder.setEnabled(exists)
            self.btn_tree_preview.setText("OPEN FOLDER" if is_dir else "PREVIEW / OPEN")
        else:
            self.btn_tree_preview.setEnabled(False)
            self.btn_tree_ext.setEnabled(False)
            self.btn_tree_folder.setEnabled(False)

    def _on_tree_double_clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        raw_path = item.data(0, Qt.UserRole)
        is_dir = bool(item.data(0, Qt.UserRole + 1))
        if not raw_path:
            return
        p = Path(str(raw_path))
        if is_dir:
            item.setExpanded(not item.isExpanded())
        else:
            self._preview_path(p)

    def _preview_selected(self) -> None:
        if self._selected_path is None:
            return
        if self._selected_is_dir:
            open_folder_for(self._selected_path, self)
        else:
            self._preview_path(self._selected_path)

    def _preview_path(self, path: Path) -> None:
        if not path.exists():
            return
        if path.is_dir():
            open_folder_for(path, self)
            return
        ArtifactPreviewDialog(path, parent=self).exec()

    def _open_selected_external(self) -> None:
        if self._selected_path is not None:
            open_path_external(self._selected_path, self)

    def _open_selected_folder(self) -> None:
        if self._selected_path is not None:
            open_folder_for(self._selected_path, self)

    # ------------------------------------------------------------- provenance
    def _populate_provenance(self) -> None:
        while self.prov_layout.count():
            item = self.prov_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
            elif item.layout() is not None:
                self._clear_layout(item.layout())

        r2 = self._r2
        prov = r2.get("provenance", {}) if isinstance(r2, dict) else {}
        integrity = r2.get("integrity", {}) if isinstance(r2, dict) else {}
        tech = r2.get("technical_evidence", {}) if isinstance(r2, dict) else {}
        extra_paths = self._extras or {}

        # R2 status/provenance summary
        if not r2.get("present"):
            self.prov_layout.addWidget(Banner(
                "r2_benchmark_official.json has not been generated yet — provenance and blind-integrity audit will appear once the official R2 run completes.",
                kind="warn",
            ))
        else:
            mode = str(r2.get("mode") or "unknown").upper()
            official = bool(r2.get("is_official"))
            grid_items = [
                ("Run ID", r2.get("run_id") or "—"),
                ("Mode", f"{mode}" + (" (verified official evidence)" if official else " — not official evidence")),
                ("Generated (UTC)", fmt_timestamp(r2.get("generated_at_utc"))),
                ("Git commit", str(prov.get("git_commit") or "—")[:40] + (" (dirty working tree)" if prov.get("git_dirty") else "")),
                ("Seed", prov.get("seed", "—")),
                ("Dataset hash", str(prov.get("dataset_hash") or "—")[:32]),
                ("Config hash", str(prov.get("config_hash") or "—")[:32]),
                ("Elapsed", f"{prov.get('elapsed_s')} s" if prov.get("elapsed_s") is not None else "—"),
                ("Environment", self._fmt_env(prov.get("environment"))),
                ("Hardware", self._fmt_env(prov.get("hardware"))),
                ("Device", prov.get("device") or (prov.get("environment") or {}).get("device") or "—"),
                ("Benchmark start (UTC)", fmt_timestamp(prov.get("started_at_utc"))),
            ]
            self.prov_layout.addWidget(KeyValueGrid(grid_items, columns=2))

            # Checkpoints
            checkpoints = prov.get("checkpoints")
            if isinstance(checkpoints, dict) and checkpoints:
                lbl = QLabel("CHECKPOINTS & CHECKPOINT SHA-256")
                lbl.setStyleSheet(f"color: {T.TEXT_MUTED}; font-size: 10px; font-weight: 800; letter-spacing: 1px;")
                self.prov_layout.addWidget(lbl)
                tbl = QTableWidget(len(checkpoints), 4)
                tbl.setHorizontalHeaderLabels(["Model component", "Path", "SHA-256", "Classes / detail"])
                tbl.setEditTriggers(QTableWidget.NoEditTriggers)
                tbl.verticalHeader().setVisible(False)
                tbl.setAlternatingRowColors(True)
                tbl.setWordWrap(True)
                for i, (name, info) in enumerate(checkpoints.items()):
                    info = info if isinstance(info, dict) else {"value": info}
                    detail_parts = []
                    for k in ("classes", "trained_classes", "weight_1d", "weight_2d", "mode", "decision_rule"):
                        if k in info and info[k] is not None:
                            detail_parts.append(f"{k}={info[k]}")
                    _set_text_cell(tbl, i, 0, name, T.CYAN, bold=True)
                    _set_text_cell(tbl, i, 1, info.get("path", "—"), T.TEXT_SECONDARY)
                    _set_text_cell(tbl, i, 2, info.get("sha256", "—"), T.MONO)
                    _set_text_cell(tbl, i, 3, "; ".join(detail_parts) or "—", T.TEXT_SECONDARY)
                tbl.resizeColumnsToContents()
                tbl.resizeRowsToContents()
                h = tbl.horizontalHeader().height() + 8 + sum(min(46, max(28, tbl.rowHeight(r))) for r in range(tbl.rowCount()))
                tbl.setFixedHeight(min(max(h, 100), 380))
                tbl.setColumnWidth(0, 160)
                tbl.setColumnWidth(1, 280)
                tbl.setColumnWidth(2, 300)
                self.prov_layout.addWidget(tbl)

            fusion_cfg = prov.get("fusion_config")
            if isinstance(fusion_cfg, dict) and fusion_cfg:
                self.prov_layout.addWidget(KeyValueGrid(
                    [
                        ("Fusion config", fusion_cfg.get("path", "—")),
                        ("Fusion SHA-256", str(fusion_cfg.get("sha256") or "—")[:40]),
                        ("Fusion mode / rule", f"{fusion_cfg.get('mode', '—')} · {fusion_cfg.get('decision_rule', '—')}"),
                        ("Weights (1D / 2D)", f"{fusion_cfg.get('weight_1d', '—')} / {fusion_cfg.get('weight_2d', '—')}"),
                    ],
                    columns=2,
                ))

        # Blind integrity audit
        integ_card = QFrame()
        integ_card.setObjectName("InnerCard")
        il = QVBoxLayout(integ_card)
        il.setContentsMargins(12, 10, 12, 10)
        il.setSpacing(8)
        header_row = QHBoxLayout()
        hlbl = QLabel("BLIND-INTEGRITY & REPRODUCIBILITY AUDIT")
        hlbl.setStyleSheet(f"color: {T.CYAN}; font-size: 11px; font-weight: 800; letter-spacing: 1px;")
        header_row.addWidget(hlbl)
        header_row.addStretch(1)
        audit_path = extra_paths.get("integrity_audit_md")
        if audit_path:
            btn_doc = make_button("OPEN INTEGRITY AUDIT DOC", "MiniBtn")
            btn_doc.clicked.connect(lambda: self._preview_path(resolve_path(audit_path)))
            header_row.addWidget(btn_doc)
            btn_doc_ext = make_button("OPEN EXTERNALLY", "MiniBtn")
            btn_doc_ext.clicked.connect(lambda: open_path_external(resolve_path(audit_path), self))
            header_row.addWidget(btn_doc_ext)
        il.addLayout(header_row)

        checks = integrity.get("checks") or []
        summary = integrity.get("summary") or ""
        if not integrity.get("present") and not checks:
            il.addWidget(Banner(
                "No blind-integrity audit section found in the R2 artifact yet (expected technical_evidence.blind_integrity / blind_integrity).",
                kind="warn",
            ))
        else:
            if summary:
                s_lbl = QLabel(f"Audit status: {summary}")
                s_lbl.setWordWrap(True)
                s_lbl.setStyleSheet(f"color: {T.TEXT}; font-size: 11px;")
                il.addWidget(s_lbl)
            for key, label in [
                ("forbidden_signals_found", "Forbidden signals found"),
                ("fixes_applied", "Fixes applied"),
            ]:
                val = integrity.get(key)
                if val:
                    text = "; ".join(str(x) for x in val) if isinstance(val, list) else str(val)
                    row_lbl = QLabel(f"{label}: {text}")
                    row_lbl.setWordWrap(True)
                    row_lbl.setStyleSheet(f"color: {T.TEXT_SECONDARY}; font-size: 11px;")
                    il.addWidget(row_lbl)
            contract = integrity.get("inference_input_contract")
            if contract:
                self._add_contract(il, contract)
            if checks:
                tbl = QTableWidget(len(checks), 3)
                tbl.setHorizontalHeaderLabels(["Integrity check", "Status", "Evidence / notes"])
                tbl.setEditTriggers(QTableWidget.NoEditTriggers)
                tbl.verticalHeader().setVisible(False)
                tbl.setAlternatingRowColors(True)
                tbl.setWordWrap(True)
                for i, chk in enumerate(checks):
                    _set_text_cell(tbl, i, 0, chk.get("name", "check"), T.TEXT, bold=True)
                    holder = QWidget()
                    hlay = QHBoxLayout(holder)
                    hlay.setContentsMargins(4, 2, 4, 2)
                    hlay.addWidget(StatusBadge(str(chk.get("status", "NOT TESTED"))))
                    hlay.addStretch(1)
                    tbl.setCellWidget(i, 1, holder)
                    detail = chk.get("detail") or chk.get("evidence") or chk.get("notes") or ""
                    _set_text_cell(tbl, i, 2, detail, T.TEXT_SECONDARY)
                tbl.resizeColumnsToContents()
                tbl.resizeRowsToContents()
                tbl.setColumnWidth(0, 260)
                tbl.setColumnWidth(1, 118)
                tbl.setColumnWidth(2, 560)
                h = tbl.horizontalHeader().height() + 8 + sum(max(40, tbl.rowHeight(r)) for r in range(tbl.rowCount()))
                tbl.setFixedHeight(min(max(h, 100), 520))
                il.addWidget(tbl)
        self.prov_layout.addWidget(integ_card)

        # R1 live-vs-recorded provenance
        r1 = self._r1
        r1_card = QFrame()
        r1_card.setObjectName("InnerCard")
        rl = QVBoxLayout(r1_card)
        rl.setContentsMargins(12, 10, 12, 10)
        rl.setSpacing(6)
        r1_title = QLabel("R1 PROVENANCE — LIVE vs RECORDED DISTINCTION")
        r1_title.setStyleSheet(f"color: {T.CYAN}; font-size: 11px; font-weight: 800; letter-spacing: 1px;")
        rl.addWidget(r1_title)
        if not r1.get("present"):
            rl.addWidget(Banner("r1_measurements.json has not been generated yet — R1 provenance will appear after the R1 run completes.", kind="warn"))
        else:
            live = r1.get("live_reception", {}) or {}
            real = r1.get("real_sources", []) or []
            lines = [
                f"Live RF reception established: {'YES' if r1.get('live_established') else 'NO'} · status: {live.get('status', '—')}",
                "Official live RF reception demonstrated: "
                + str(bool(live.get("official_live_reception_demonstrated"))) + " · recorded OTA replay is live RF: "
                + str(bool(live.get("recorded_ota_replay_is_live_rf", False))),
                "RTL-SDR probe: " + self._fmt_env(live.get("rtl_sdr")),
                "KiwiSDR probe: " + self._fmt_env(live.get("kiwisdr")),
            ]
            for src in real:
                prov = src.get("provenance", {}) or {}
                lines.append(
                    f"{src.get('slot') or src.get('source_id')}: {src.get('classification')} · {src.get('label')} · "
                    f"{src.get('input', {}).get('file') or prov.get('local_file') or '—'} · "
                    f"SR {fmt_hz(src.get('input', {}).get('sample_rate_hz'))} · CF {fmt_hz(src.get('input', {}).get('center_freq_hz'))} · "
                    f"SHA-256 {str(src.get('input', {}).get('sha256') or prov.get('sha256') or '—')[:20]}… · "
                    f"source {prov.get('source_url') or '—'}"
                )
            for line in lines:
                lbl = QLabel(line)
                lbl.setWordWrap(True)
                lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
                lbl.setStyleSheet(f"color: {T.TEXT_SECONDARY}; font-size: 11px;")
                rl.addWidget(lbl)
            limitations = r1.get("limitations") or []
            if limitations:
                lim = "R1 limitations: " + " · ".join(str(x) for x in limitations[:5])
                lbl = QLabel(lim)
                lbl.setWordWrap(True)
                lbl.setStyleSheet(f"color: {T.AMBER}; font-size: 11px;")
                rl.addWidget(lbl)
            r1_paths = []
            if r1.get("rel_path"):
                r1_paths.append(r1["rel_path"])
            if r1.get("waveform_png"):
                r1_paths.append(r1["waveform_png"])
            if r1_paths:
                btns = QHBoxLayout()
                for p in r1_paths:
                    b = make_button(f"OPEN {Path(p).name}", "MiniBtn")
                    b.clicked.connect(lambda _=False, pp=p: self._preview_path(resolve_path(pp)))
                    btns.addWidget(b)
                btns.addStretch(1)
                rl.addLayout(btns)
        self.prov_layout.addWidget(r1_card)

        # Artifact availability matrix
        avail_card = QFrame()
        avail_card.setObjectName("InnerCard")
        al = QVBoxLayout(avail_card)
        al.setContentsMargins(12, 10, 12, 10)
        al.setSpacing(6)
        at = QLabel("EXPECTED ARTIFACT PATHS & AVAILABILITY")
        at.setStyleSheet(f"color: {T.CYAN}; font-size: 11px; font-weight: 800; letter-spacing: 1px;")
        al.addWidget(at)
        expected = [
            ("requirements.json", ARTIFACT_DIR / "requirements.json", "Official eight-check status record"),
            ("r1_measurements.json", ARTIFACT_DIR / "r1_measurements.json", "R1 sources, burst queue, triage, latency and provenance"),
            ("r1_waveforms.png", ARTIFACT_DIR / "r1_waveforms.png", "R1 waveform evidence artifact"),
            ("r2_benchmark_official.json", ARTIFACT_DIR / "r2_benchmark_official.json", "Official R2 dataset/classification/recovery/Top-K artifact"),
            ("r2_benchmark_quick.json", ARTIFACT_DIR / "r2_benchmark_quick.json", "Quick diagnostic artifact (not official evidence)"),
            ("r2_accuracy_vs_snr.png", ARTIFACT_DIR / "r2_accuracy_vs_snr.png", "Accuracy-vs-SNR chart artifact"),
            ("r2_confusion_matrix.png", ARTIFACT_DIR / "r2_confusion_matrix.png", "Confusion matrix artifact"),
            ("r2_per_mod_crc_snr_ge_12.png", ARTIFACT_DIR / "r2_per_mod_crc_snr_ge_12.png", "Per-modulation CRC artifact"),
            ("r2_topk_overall.png", ARTIFACT_DIR / "r2_topk_overall.png", "Top-1 vs Top-K artifact"),
            ("recordings/ota/manifest.json", REPO_ROOT / "recordings/ota/manifest.json", "Declared OTA recording provenance"),
            ("docs/mentor_demo/R2_INTEGRITY_AUDIT.md", REPO_ROOT / "docs/mentor_demo/R2_INTEGRITY_AUDIT.md", "Blind-integrity audit report"),
            ("startup_validation.json", ARTIFACT_DIR / "startup_validation.json", "Environment / checkpoint / dependency validation"),
        ]
        for name, path, desc in expected:
            row = QHBoxLayout()
            row.setSpacing(8)
            exists = path.is_file()
            mark = QLabel("● FOUND" if exists else "○ MISSING")
            mark.setStyleSheet(f"color: {T.GREEN if exists else T.TEXT_MUTED}; font-size: 10px; font-weight: 800;")
            mark.setFixedWidth(82)
            row.addWidget(mark)
            n_lbl = QLabel(str(relpath(path)))
            n_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            n_lbl.setStyleSheet(f"color: {T.TEXT if exists else T.TEXT_SECONDARY}; font-family: 'Consolas', monospace; font-size: 10px;")
            n_lbl.setMinimumWidth(320)
            row.addWidget(n_lbl)
            d_lbl = QLabel(desc)
            d_lbl.setStyleSheet(f"color: {T.TEXT_MUTED}; font-size: 10px;")
            d_lbl.setWordWrap(True)
            row.addWidget(d_lbl, 1)
            if exists:
                b = make_button("PREVIEW", "MiniBtn")
                b.clicked.connect(lambda _=False, pp=path: self._preview_path(pp))
                row.addWidget(b)
                b2 = make_button("OPEN", "MiniBtn")
                b2.clicked.connect(lambda _=False, pp=path: open_path_external(pp, self))
                row.addWidget(b2)
            al.addLayout(row)
        self.prov_layout.addWidget(avail_card)

        # Limitations
        limitations = r2.get("limitations") or [] if isinstance(r2, dict) else []
        if limitations:
            l_card = QFrame()
            l_card.setObjectName("BannerWarn")
            ll = QVBoxLayout(l_card)
            ll.setContentsMargins(12, 10, 12, 10)
            ll.setSpacing(4)
            lt = QLabel("LIMITATIONS REPORTED BY THE VERIFIED RUN")
            lt.setStyleSheet(f"color: {T.AMBER}; font-size: 11px; font-weight: 800; letter-spacing: 1px;")
            ll.addWidget(lt)
            for lim in limitations:
                lbl = QLabel(f"• {lim}")
                lbl.setWordWrap(True)
                lbl.setStyleSheet(f"color: {T.TEXT}; font-size: 11px;")
                ll.addWidget(lbl)
            self.prov_layout.addWidget(l_card)

    def _add_contract(self, layout, contract: Any) -> None:
        lbl = QLabel("INFERENCE INPUT CONTRACT")
        lbl.setStyleSheet(f"color: {T.TEXT_MUTED}; font-size: 10px; font-weight: 800; letter-spacing: 1px;")
        layout.addWidget(lbl)
        if isinstance(contract, dict):
            items = [(str(k), str(v)) for k, v in contract.items()]
        else:
            items = [("Contract", str(contract))]
        layout.addWidget(KeyValueGrid(items, columns=1))

    @staticmethod
    def _fmt_env(val: Any) -> str:
        if val is None:
            return "—"
        if isinstance(val, dict):
            parts = []
            for k, v in val.items():
                if isinstance(v, (dict, list)):
                    parts.append(f"{k}={str(v)[:80]}")
                elif v not in (None, ""):
                    parts.append(f"{k}={v}")
            return " · ".join(parts) if parts else "—"
        return str(val)
