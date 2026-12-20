"""
ASTRA Signal World Widget.
Primary central viewport hosting the 3D OpenGL signal processing environment and camera controller.
"""

from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QFrame
from PySide6.QtCore import QTimer, Qt
import pyqtgraph.opengl as gl
from typing import Optional, Dict, Any, List

from .scene_manager import SignalWorldSceneManager
from .camera_controller import CameraController
from ..theme.theme_manager import ThemeManager


class SmoothGLViewWidget(gl.GLViewWidget):
    """GLViewWidget with dampened mouse wheel zoom to prevent sudden jumping."""
    
    def wheelEvent(self, ev):
        delta = ev.angleDelta().y()
        if delta == 0:
            delta = ev.angleDelta().x()
        # Scale down zoom step by 75% for ultra-smooth tracking
        d = float(delta) * 0.025
        self.opts['distance'] = max(5.0, min(300.0, self.opts['distance'] * (0.999 ** d)))
        self.update()


class SignalWorldWidget(QWidget):
    """Interactive 3D Signal Processing Observatory Widget."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.tm = ThemeManager.get_instance()
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(0)

        # 1. 3D OpenGL Viewport with smooth zoom dampening (synced to minimal light theme)
        self.gl_view = SmoothGLViewWidget()
        self.gl_view.setBackgroundColor("#F7F8FA")
        self.layout.addWidget(self.gl_view)

        # 2. Camera & Scene Controllers
        self.camera = CameraController(self.gl_view)
        self.camera.reset_view()

        self.scene_manager = SignalWorldSceneManager(self.gl_view)

        # 3. Floating HUD / Camera Overlay Bar & Right Top-K Candidates Card
        self._build_hud_overlay()
        self._build_topk_overlay()

        # 4. 60 FPS Render Timer
        self.fps_timer = QTimer(self)
        self.fps_timer.setInterval(16)  # ~60 FPS
        self.fps_timer.timeout.connect(self._on_render_tick)
        self.fps_timer.start()

    def _build_hud_overlay(self):
        """Top overlay controls for quick camera angles and view reset."""
        self.hud_frame = QFrame(self)
        self.hud_frame.setGeometry(12, 12, 420, 36)
        self.hud_frame.setStyleSheet("""
            QFrame {
                background-color: rgba(255, 255, 255, 0.94);
                border: 1px solid #E2E8F0;
                border-radius: 6px;
            }
            QPushButton {
                background-color: transparent;
                border: none;
                color: #475569;
                font-size: 11px;
                font-weight: 600;
                padding: 4px 8px;
            }
            QPushButton:hover {
                color: #1E293B;
            }
        """)

        hud_layout = QHBoxLayout(self.hud_frame)
        hud_layout.setContentsMargins(6, 2, 6, 2)

        lbl = QLabel("3D WORLD:")
        lbl.setStyleSheet("color: #334155; font-weight: bold; font-size: 10px; border: none;")
        hud_layout.addWidget(lbl)

        btn_reset = QPushButton("RESET")
        btn_reset.clicked.connect(self.camera.reset_view)
        hud_layout.addWidget(btn_reset)

        btn_top = QPushButton("TOP")
        btn_top.clicked.connect(self.camera.set_top_view)
        hud_layout.addWidget(btn_top)

        btn_front = QPushButton("FRONT")
        btn_front.clicked.connect(self.camera.set_front_view)
        hud_layout.addWidget(btn_front)

        btn_tunnel = QPushButton("TUNNEL")
        btn_tunnel.clicked.connect(self.camera.set_tunnel_view)
        hud_layout.addWidget(btn_tunnel)

        hud_layout.addStretch()

    def _build_topk_overlay(self):
        """Right-side overlay card displaying Top-K candidates and their scores."""
        self.topk_frame = QFrame(self)
        self.topk_frame.setStyleSheet("""
            QFrame {
                background-color: rgba(255, 255, 255, 0.94);
                border: 1px solid #E2E8F0;
                border-radius: 6px;
            }
        """)
        self.topk_layout = QVBoxLayout(self.topk_frame)
        self.topk_layout.setContentsMargins(10, 10, 10, 10)
        self.topk_layout.setSpacing(6)

        hdr = QLabel("TOP-K CANDIDATES")
        hdr.setStyleSheet("color: #64748B; font-weight: bold; font-size: 10px; letter-spacing: 1px; border: none;")
        self.topk_layout.addWidget(hdr)

        self.topk_rows_layout = QVBoxLayout()
        self.topk_rows_layout.setSpacing(5)
        self.topk_layout.addLayout(self.topk_rows_layout)
        self.topk_layout.addStretch()

        self.clear_top_k()
        self._position_topk_overlay()

    def _position_topk_overlay(self):
        if hasattr(self, "topk_frame"):
            w = 250
            h = max(180, min(340, self.height() - 24))
            x = max(12, self.width() - w - 12)
            self.topk_frame.setGeometry(x, 12, w, h)
            self.topk_frame.show()
            self.topk_frame.raise_()

    def clear_top_k(self):
        """Resets Top-K candidate overlay."""
        self._set_topk_placeholder("Awaiting analysis...")

    def _set_topk_placeholder(self, text: str):
        while self.topk_rows_layout.count():
            item = self.topk_rows_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        lbl = QLabel(text)
        lbl.setStyleSheet("color: #5d6d88; font-size: 11px; border: none;")
        self.topk_rows_layout.addWidget(lbl)

    def update_top_k(self, candidates: List[Dict[str, Any]]):
        """Populates Top-K candidates and their scores inside the 3D viewport overlay."""
        while self.topk_rows_layout.count():
            item = self.topk_rows_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not candidates:
            self._set_topk_placeholder("No candidates")
            return

        for idx, cand in enumerate(candidates[:5]):
            mod = str(cand.get("modulation") or cand.get("class") or "UNKNOWN")
            score = float(cand.get("score", cand.get("probability", cand.get("pipeline_score", 0.0))))
            baud = float(cand.get("symbol_rate", cand.get("symbol_rate_hz", 0.0)) or 0.0)

            row = QFrame()
            border_col = "#2E6F40" if idx == 0 else "#E2E8F0"
            row.setStyleSheet(f"""
                QFrame {{
                    background-color: {'#E6F4EA' if idx == 0 else '#F7F8FA'};
                    border: 1px solid {border_col};
                    border-radius: 4px;
                }}
            """)
            r_lay = QHBoxLayout(row)
            r_lay.setContentsMargins(8, 5, 8, 5)

            left_txt = f"#{idx + 1}  {mod}"
            if baud > 0:
                left_txt += f" @ {baud:,.0f} Bd"
            lbl_left = QLabel(left_txt)
            lbl_left.setStyleSheet(
                f"color: {'#2E6F40' if idx == 0 else '#1E293B'}; font-size: 11px; font-weight: bold; border: none;"
            )
            lbl_score = QLabel(f"{score:.3f}")
            lbl_score.setStyleSheet(
                f"color: {'#2E6F40' if idx == 0 else '#64748B'}; font-size: 11px; font-family: Consolas, monospace; font-weight: bold; border: none;"
            )
            lbl_score.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

            r_lay.addWidget(lbl_left)
            r_lay.addStretch()
            r_lay.addWidget(lbl_score)
            self.topk_rows_layout.addWidget(row)
        self._position_topk_overlay()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "hud_frame"):
            self.hud_frame.setGeometry(12, 12, 380, 36)
        self._position_topk_overlay()

    def switch_stage(self, stage_id: int):
        """Switches visual scene to match requested stage."""
        self.scene_manager.switch_to_stage(stage_id)

    def feed_data(self, stage_id: int, data: Dict[str, Any]):
        """Passes real pipeline result to active/target scene."""
        self.scene_manager.feed_stage_data(stage_id, data)

    def _on_render_tick(self):
        """Ticks 60 FPS animation."""
        self.scene_manager.update(0.016)
