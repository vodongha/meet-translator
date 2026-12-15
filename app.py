"""Phiên dịch họp: live English -> Vietnamese subtitles for whatever plays on the speakers."""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
LOG_PATH = APP_DIR / "app.log"

# pythonw has no console: sys.stdout/stderr are None and any library that prints
# (download progress bars, warnings) crashes the app without a word. Send it all to a log.
if sys.stdout is None or sys.stderr is None:
    _log = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or _log
    sys.stderr = sys.stderr or _log
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _log_exception(exc_type, exc, tb) -> None:
    text = "".join(traceback.format_exception(exc_type, exc, tb))
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(text + "\n")
    sys.__excepthook__(exc_type, exc, tb)


sys.excepthook = _log_exception
threading.excepthook = lambda a: _log_exception(a.exc_type, a.exc_value, a.exc_traceback)

from PySide6.QtCore import QDir, QLockFile, QObject, QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QCursor, QFont, QGuiApplication, QIcon, QMouseEvent
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QMessageBox, QPushButton,
                               QScrollArea, QSizeGrip, QVBoxLayout, QWidget)

from speakers import ME, OTHERS

# audio_capture and pipeline load numpy, PortAudio, Whisper and the Claude SDK: right after
# Windows starts that takes up to a minute or two, so main() imports them after the window shows.

DEFAULT_CONFIG = {
    # "claude_code": your Claude account via the Claude Code CLI (no API key needed)
    # "api": the Claude API with ANTHROPIC_API_KEY
    "translator": "claude_code",
    # sonnet at low effort answers without thinking: faster than haiku, which still
    # thinks 300-500 tokens per line at low effort, and more accurate
    "claude_code_model": "sonnet",
    "claude_code_sessions": 3,
    # names, products and terms of your meetings: Whisper hears them better and Claude
    # keeps their spelling, e.g. ["konfipay", "EBICS", "sprint review", "Martin"]
    "glossary": [],
    "claude_model": "claude-opus-5-5",
    "claude_effort": "low",
    "target_language": "Vietnamese",
    # quick offline draft translation, shown until Claude's arrives
    "local_draft": True,
    "local_model_dir": "models/opus-mt-en-vi",
    # Speech recognition on the Intel GPU (OpenVINO) when this model is present
    # (setup_models.bat downloads it): small.en in about 0.3-0.6 s a line.
    "whisper_gpu_model_dir": "models/whisper-small.en-fp16-ov",
    "whisper_device": "GPU",  # "GPU", "NPU" or "CPU"
    # CPU fallback. distil-small.en: as accurate as small.en, 2.5x faster on CPU
    "whisper_model": "distil-small.en",
    "live_captions": True,
    "live_caption_model": "base.en",
    "capture_mic": True,
    "silence_ms": 500,
    "max_segment_seconds": 8,
    "soft_cut_seconds": 4,
    "font_size": 15,
    "opacity": 0.95,
}


def load_config() -> dict:
    path = APP_DIR / "config.json"
    config = dict(DEFAULT_CONFIG)
    if path.exists():
        config.update(json.loads(path.read_text(encoding="utf-8")))
    else:
        path.write_text(json.dumps(DEFAULT_CONFIG, indent=2), encoding="utf-8")
    return config


class Bridge(QObject):
    """Carries worker-thread events onto the Qt UI thread."""
    line = Signal(object)
    partial = Signal(str, str, str)  # speaker, key, live English
    drop = Signal(str)  # key of a line that turned out to be noise
    draft = Signal(int, str)  # line id, offline draft translation
    delta = Signal(int, str)
    done = Signal(int)
    error = Signal(int, str)
    status = Signal(str)


STYLE = """
#panel { background: #1f1f1f; border: 1px solid #3a3a3a; border-radius: 12px; }
#header { border-bottom: 1px solid #333; }
#title { color: #e8e8e8; font-weight: 600; }
QPushButton { color: #cfcfcf; background: transparent; border: none; padding: 4px 8px;
              border-radius: 6px; }
QPushButton:hover { background: #333; }
QPushButton#rec { color: #f19c9c; }
QScrollArea, #lines { background: transparent; border: none; }
QScrollBar:vertical { background: transparent; width: 8px; }
QScrollBar::handle:vertical { background: #555; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
#bubble { background: #2b2b2b; border-radius: 10px; }
#bubble_me { background: #22303f; border-radius: 10px; }
#status { color: #8a8a8a; }
"""


class Bubble(QFrame):
    """One spoken line. Its text goes through up to three stages:

    1. live English while the person is still talking (grey, italic),
    2. final English + a quick offline draft translation (dim yellow, italic),
    3. Claude's translation, which replaces the draft (bright yellow).
    """

    EN_LIVE, EN_FINAL = "#a8a8a8", "#f2f2f2"
    VI_DRAFT, VI_CLAUDE, VI_ERROR = "#b9a76e", "#f0c94a", "#e07a7a"

    def __init__(self, english: str, font_size: int, speaker: str = OTHERS, live: bool = False):
        super().__init__()
        self.font_size = font_size
        self.setObjectName("bubble_me" if speaker == ME else "bubble")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 6, 12, 8)
        layout.setSpacing(3)
        who = QLabel("TÔI" if speaker == ME else "NGƯỜI KHÁC")
        who.setStyleSheet("color: %s; font-size: 10px; font-weight: 600; letter-spacing: 1px;"
                          % ("#7fb3ff" if speaker == ME else "#8a8a8a"))
        layout.addWidget(who)
        self.en = QLabel()
        self.vi = QLabel()
        for label in (self.en, self.vi):
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            layout.addWidget(label)
        self._vi_text = ""
        self._claude_started = False
        self._draft = ""
        self.set_english(english, final=not live)

    def _style(self, label: QLabel, color: str, italic: bool) -> None:
        label.setStyleSheet(f"color: {color}; font-size: {self.font_size}px;"
                            f" font-style: {'italic' if italic else 'normal'};")

    def set_english(self, text: str, final: bool) -> None:
        self.en.setText(text + ("" if final else " …"))
        self._style(self.en, self.EN_FINAL if final else self.EN_LIVE, italic=not final)
        if final and not self._draft and not self._claude_started:
            self.vi.setText("…")
            self._style(self.vi, self.VI_DRAFT, italic=True)
        self.vi.setVisible(final)

    def set_draft(self, text: str) -> None:
        if self._claude_started:
            return
        self._draft = text
        self.vi.setText(text)
        self._style(self.vi, self.VI_DRAFT, italic=True)
        self.vi.setToolTip("Bản dịch nhanh trên máy, đang chờ Claude")

    def append(self, text: str) -> None:
        if not self._claude_started:
            self._claude_started = True
            self._style(self.vi, self.VI_CLAUDE, italic=False)
            self.vi.setToolTip("Claude")
        self._vi_text += text
        self.vi.setText(self._vi_text)

    def fail(self, message: str) -> None:
        if self._draft and not self._claude_started:
            # Keep the draft readable; say why Claude's version did not come.
            self.vi.setToolTip(f"Claude không dịch được: {message}")
            return
        self.vi.setText(f"⚠ {message}")
        self._style(self.vi, self.VI_ERROR, italic=False)


class Overlay(QWidget):
    def __init__(self, config: dict):
        # A normal window (not Qt.Tool) so it has a taskbar button: minimised with "—", it
        # comes back with a click on that button. WindowMinimizeButtonHint lets the taskbar
        # button minimise it again even though the window has no frame.
        super().__init__(None, Qt.Window | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint
                         | Qt.WindowMinimizeButtonHint)
        self.config = config
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setWindowOpacity(config["opacity"])
        self.setWindowTitle("Phiên dịch họp")
        self.resize(560, 620)
        self.bubbles: dict[int, Bubble] = {}  # by line id
        self.by_key: dict[str, Bubble] = {}  # by utterance key, live and final
        self.final_keys: set[str] = set()
        self._drag: QPoint | None = None

        panel = QFrame(objectName="panel")
        panel.setStyleSheet(STYLE)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(panel)
        root = QVBoxLayout(panel)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QFrame(objectName="header")
        h = QHBoxLayout(header)
        h.setContentsMargins(14, 8, 8, 8)
        title = QLabel("Phiên dịch họp  EN → VI", objectName="title")
        self.pause_btn = QPushButton("⏸ Tạm dừng", objectName="rec")
        self.pause_btn.clicked.connect(self.toggle_pause)
        clear_btn = QPushButton("Xoá")
        clear_btn.clicked.connect(self.clear)
        min_btn = QPushButton("—")
        min_btn.clicked.connect(self.showMinimized)
        close_btn = QPushButton("✕")
        close_btn.clicked.connect(QApplication.quit)
        h.addWidget(title)
        h.addStretch()
        for b in (self.pause_btn, clear_btn, min_btn, close_btn):
            h.addWidget(b)
        root.addWidget(header)
        self.header = header

        self.lines = QWidget(objectName="lines")
        self.lines_layout = QVBoxLayout(self.lines)
        self.lines_layout.setContentsMargins(12, 10, 12, 10)
        self.lines_layout.setSpacing(8)
        self.lines_layout.addStretch()
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(self.lines)
        self.scroll.verticalScrollBar().rangeChanged.connect(self._autoscroll)
        root.addWidget(self.scroll, 1)

        footer = QHBoxLayout()
        footer.setContentsMargins(14, 4, 4, 4)
        self.status = QLabel("Đang khởi động…", objectName="status")
        footer.addWidget(self.status, 1)
        footer.addWidget(QSizeGrip(self), 0, Qt.AlignBottom | Qt.AlignRight)
        root.addLayout(footer)

        self._stick_to_bottom = True
        self.scroll.verticalScrollBar().valueChanged.connect(self._track_scroll)

    # --- window dragging by the header ---------------------------------
    def mousePressEvent(self, e: QMouseEvent) -> None:
        if e.button() == Qt.LeftButton and e.position().y() <= self.header.height():
            self._drag = e.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        if self._drag is not None:
            self.move(e.globalPosition().toPoint() - self._drag)

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:
        self._drag = None

    # --- lines ------------------------------------------------------------
    def _track_scroll(self, value: int) -> None:
        bar = self.scroll.verticalScrollBar()
        self._stick_to_bottom = value >= bar.maximum() - 20

    def _autoscroll(self, _min: int, maximum: int) -> None:
        if self._stick_to_bottom:
            self.scroll.verticalScrollBar().setValue(maximum)

    def _new_bubble(self, english: str, speaker: str, live: bool) -> Bubble:
        bubble = Bubble(english, self.config["font_size"], speaker, live=live)
        self.lines_layout.insertWidget(self.lines_layout.count() - 1, bubble)
        return bubble

    def add_partial(self, speaker: str, key: str, text: str) -> None:
        if key in self.final_keys:
            return  # the final text is already there; this one came late
        bubble = self.by_key.get(key)
        if bubble is None:
            self.by_key[key] = self._new_bubble(text, speaker, live=True)
        else:
            bubble.set_english(text, final=False)

    def add_line(self, line: Line) -> None:
        self.final_keys.add(line.key)
        bubble = self.by_key.get(line.key)
        if bubble is None:
            bubble = self._new_bubble(line.english, line.speaker, live=False)
            if line.key:
                self.by_key[line.key] = bubble
        else:
            bubble.set_english(line.english, final=True)
        self.bubbles[line.id] = bubble

    def drop(self, key: str) -> None:
        self.final_keys.add(key)
        bubble = self.by_key.pop(key, None)
        if bubble is not None:
            bubble.deleteLater()

    def add_draft(self, line_id: int, text: str) -> None:
        if line_id in self.bubbles:
            self.bubbles[line_id].set_draft(text)

    def add_delta(self, line_id: int, text: str) -> None:
        if line_id in self.bubbles:
            self.bubbles[line_id].append(text)

    def show_error(self, line_id: int, message: str) -> None:
        if line_id in self.bubbles:
            self.bubbles[line_id].fail(message)

    def clear(self) -> None:
        for bubble in set(self.bubbles.values()) | set(self.by_key.values()):
            bubble.deleteLater()
        self.bubbles.clear()
        self.final_keys.update(self.by_key)  # late partials must not bring them back
        self.by_key.clear()

    def toggle_pause(self) -> None:
        paused = self.paused
        if paused.is_set():
            paused.clear()
            self.pause_btn.setText("⏸ Tạm dừng")
            self.status.setText(self.listening_text)
        else:
            paused.set()
            self.pause_btn.setText("▶ Tiếp tục")
            self.status.setText("Đã tạm dừng")


def has_credentials() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                or os.environ.get("ANTHROPIC_PROFILE")
                or (Path.home() / ".config" / "anthropic").exists())


class TimedQueue(queue.Queue):
    """The segment queue, noting when each (speaker, key, audio) is queued and taken."""

    def __init__(self):
        super().__init__()
        self.put_at: dict[str, tuple[float, int]] = {}
        self.got_at: dict[str, float] = {}

    def put(self, item, block=True, timeout=None):
        self.put_at[item[1]] = (time.monotonic(), self.qsize())
        super().put(item, block, timeout)

    def get(self, block=True, timeout=None):
        item = super().get(block, timeout)
        self.got_at[item[1]] = time.monotonic()
        return item


class Timing:
    """Writes one line per translated line to app.log: where its delay came from.

    All times in seconds, counted from the moment the line's audio ended (was queued):
    wait = queued until speech recognition took it, stt = recognition time,
    en = final English shown, draft = offline draft, vi1 = first Claude word,
    vi = Claude done. backlog = lines already waiting when it was queued.
    """

    def __init__(self, segments: TimedQueue):
        self.segments = segments
        self.lines: dict[int, dict] = {}

    def line(self, line: Line) -> None:
        put, backlog = self.segments.put_at.pop(line.key, (time.monotonic(), 0))
        got = self.segments.got_at.pop(line.key, put)
        now = time.monotonic()
        self.lines[line.id] = {"put": put, "backlog": backlog, "wait": got - put,
                               "stt": now - got, "en": now - put, "speaker": line.speaker,
                               "words": len(line.english.split())}

    def _mark(self, line_id: int, name: str) -> None:
        t = self.lines.get(line_id)
        if t is not None and name not in t:
            t[name] = time.monotonic() - t["put"]

    def draft(self, line_id: int, _text: str) -> None:
        self._mark(line_id, "draft")

    def delta(self, line_id: int, _text: str) -> None:
        self._mark(line_id, "vi1")

    def done(self, line_id: int, error: str | None = None) -> None:
        t = self.lines.pop(line_id, None)
        if t is None:
            return
        t["vi"] = time.monotonic() - t["put"]
        fields = " ".join(f"{k}={t[k]:.2f}" if isinstance(t[k], float) else f"{k}={t[k]}"
                          for k in ("speaker", "words", "backlog", "wait", "stt", "en", "draft",
                                    "vi1", "vi") if k in t)
        print(f"TIMING {time.strftime('%H:%M:%S')} line={line_id} {fields}"
              + (" error" if error else ""), flush=True)


SINGLE_INSTANCE_NAME = "meet-translator-show"


def _place_on_cursor_screen(window: QWidget) -> None:
    """Puts the window at the top right of the screen the mouse is on: the screen where the
    shortcut was just clicked. Left to Windows, it can open on another monitor, out of sight."""
    screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
    if window.isVisible() and window.screen() is screen:
        return
    area = screen.availableGeometry()
    window.move(max(area.left(), area.right() - window.width() - 40), area.top() + 80)


def _show_running_copy() -> bool:
    """Asks the running copy to show its window. False when it cannot be reached."""
    socket = QLocalSocket()
    socket.connectToServer(SINGLE_INSTANCE_NAME)
    if not socket.waitForConnected(1000):
        return False
    socket.disconnectFromServer()
    return True


def main() -> None:
    config = load_config()
    if sys.platform == "win32":
        # Its own taskbar identity: otherwise Windows groups the window under pythonw.exe
        # and shows the Python icon instead of the app's.
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("vodongha.meet-translator")
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    app.setWindowIcon(QIcon(str(APP_DIR / "icon.ico")))
    # Only one copy may run: a second one would listen to the same audio and halve the CPU
    # left for each. Starting it again brings the running window back instead.
    lock = QLockFile(str(Path(QDir.tempPath()) / "meet-translator.lock"))
    if not lock.tryLock(100):
        if not _show_running_copy():
            QMessageBox.information(None, "Phiên dịch họp", "Ứng dụng đang chạy rồi.")
        return
    overlay = Overlay(config)
    paused = threading.Event()
    listening_text = ("Đang nghe loa và micro…" if config["capture_mic"]
                      else "Đang nghe âm thanh hệ thống…")
    overlay.paused = paused  # the pause button works while the rest is still loading
    overlay.listening_text = listening_text
    _place_on_cursor_screen(overlay)
    overlay.show()  # status line: "Đang khởi động…" until the libraries below have loaded
    QTimer.singleShot(0, overlay.raise_)
    app.processEvents()
    server = QLocalServer()
    QLocalServer.removeServer(SINGLE_INSTANCE_NAME)
    server.listen(SINGLE_INSTANCE_NAME)

    def bring_to_front() -> None:
        while (conn := server.nextPendingConnection()) is not None:
            conn.disconnectFromServer()
        overlay.showNormal()
        _place_on_cursor_screen(overlay)
        overlay.raise_()
        overlay.activateWindow()

    server.newConnection.connect(bring_to_front)
    app.processEvents()

    from audio_capture import AudioCapture
    from pipeline import (ClaudeCodePool, Line, LocalTranslator, MeetingContext,
                          PartialTranscriber, Transcriber, Translator)

    bridge = Bridge()

    segments = TimedQueue()
    timing = Timing(segments)
    sources = ["loopback"] + (["mic"] if config["capture_mic"] else [])

    def capture_status(message: str | None) -> None:
        # None: the device works again after an error.
        bridge.status.emit(message or listening_text)

    glossary = [str(term).strip() for term in config["glossary"] if str(term).strip()]
    partials = (PartialTranscriber(bridge.partial.emit, model_size=config["live_caption_model"],
                                   glossary=glossary, busy=lambda: not segments.empty())
                if config["live_captions"] else None)
    captures = [AudioCapture(segments, source, paused, on_error=capture_status,
                             on_partial=partials.post if partials else None,
                             silence_ms=config["silence_ms"],
                             max_segment_s=config["max_segment_seconds"],
                             soft_cut_s=config["soft_cut_seconds"])
                for source in sources]

    if config["translator"] == "api":
        translator = Translator(bridge.delta.emit, bridge.done.emit, bridge.error.emit,
                                model=config["claude_model"],
                                target_language=config["target_language"],
                                effort=config["claude_effort"], glossary=glossary)
    else:
        translator = ClaudeCodePool(bridge.delta.emit, bridge.done.emit, bridge.error.emit,
                                    model=config["claude_code_model"],
                                    target_language=config["target_language"],
                                    workers=config["claude_code_sessions"], glossary=glossary)
    context = MeetingContext()
    local_dir = APP_DIR / config["local_model_dir"]
    local = (LocalTranslator(local_dir, bridge.draft.emit)
             if config["local_draft"] and LocalTranslator.available(local_dir) else None)
    transcriber = Transcriber(segments, bridge.line.emit, bridge.status.emit,
                              model_size=config["whisper_model"],
                              listening_text=listening_text, on_drop=bridge.drop.emit,
                              glossary=glossary,
                              gpu_model_dir=APP_DIR / config["whisper_gpu_model_dir"],
                              device=config["whisper_device"])

    def on_line(line: Line) -> None:
        overlay.add_line(line)
        if local is not None:
            local.submit(line)
        translator.submit(context.attach(line))

    bridge.line.connect(timing.line)
    bridge.line.connect(on_line)
    bridge.draft.connect(timing.draft)
    bridge.delta.connect(timing.delta)
    bridge.done.connect(timing.done)
    bridge.error.connect(lambda line_id, msg: timing.done(line_id, msg))
    bridge.partial.connect(overlay.add_partial)
    bridge.drop.connect(overlay.drop)
    bridge.draft.connect(overlay.add_draft)
    bridge.delta.connect(overlay.add_delta)
    bridge.error.connect(overlay.show_error)
    bridge.status.connect(overlay.status.setText)

    if config["translator"] == "api" and not has_credentials():
        overlay.status.setText("Chưa có Claude API key: đặt biến môi trường ANTHROPIC_API_KEY "
                               "rồi mở lại app.")
    translator.start()
    if local is not None:
        local.start()
    if partials is not None:
        partials.start()
    transcriber.start()
    for capture in captures:
        capture.start()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
