"""Main desktop application window and System Tray controller for PENOISA."""

from __future__ import annotations

import threading
import webbrowser
from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSystemTrayIcon,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from penoisa import __version__
from penoisa.audio.devices import (
    AudioDeviceInfo,
    find_device_by_name,
    list_input_devices,
    list_monitor_devices,
    list_output_devices,
    pick_default_input,
    pick_default_monitor_output,
    pick_default_virtual_output,
)
from penoisa.audio.engine import PenoisaAudioEngine
from penoisa.audio.integration import (
    IntegrationReport,
    diagnose_integration,
    get_integration_guide_html,
    open_system_sound_panel,
)
from penoisa.audio.linux_virtual import setup_linux_virtual_devices
from penoisa.audio.output_engine import PenoisaOutputEngine
from penoisa.platform_info import detect_platform
from penoisa.config import (
    BUILTIN_PRESETS,
    OUTPUT_PRESETS,
    AppState,
    NoiseCalibration,
    OutputProfile,
    PeripheralProfile,
    VoiceprintCalibration,
    apply_output_preset,
    apply_preset,
    delete_custom_preset,
    load_app_state,
    load_custom_presets,
    load_output_profile,
    load_profile,
    save_app_state,
    save_custom_presets,
    save_output_profile,
    save_profile,
    save_profile_as_custom_preset,
)
from penoisa.dsp.autoeq import BUILTIN_AUTOEQ_CURVES, parse_autoeq_file
from penoisa.dsp.denoisers import DenoiserManager
from penoisa.i18n import (
    SUPPORTED_LANGUAGES,
    output_preset_display_name,
    preset_display_name,
    set_language,
    t,
)
from penoisa.system_integration import (
    create_desktop_shortcut,
    is_autostart_enabled,
    set_autostart,
)
from penoisa.ui.hotkeys import DEFAULT_HOTKEYS, GlobalHotkeyManager
from penoisa.ui.mascot_widget import MascotStageWidget
from penoisa.ui.meters import DualSpectrumWidget, LevelMeterBar
from penoisa.ui.theme import DARK_STUDIO_QSS, create_app_icon
from penoisa.updater import (
    UpdateInfo,
    apply_downloaded_update,
    check_for_updates,
    download_update_asset,
    update_source_checkout,
)

PRESET_ICONS: dict[str, str] = {
    "Studio Cristalino": "✨",
    "Resgate Mic Precário": "🛠",
    "Podcast / Broadcast": "🎙",
    "Ultra-Leve (Eco)": "⚡",
    "Rádio / Walkie-Talkie": "📻",
    "Robô / Androide": "🤖",
    "Ciborgue Grave": "👾",
    "Megafone": "📢",
    "Anime Kawaii": "🌸",
    "Demônio / Boss": "😈",
    "Astronauta / Apollo": "🚀",
    "Caverna / Eco Épico": "🎤",
    "Cru (Bypass)": "🔌",
}


class _LabeledSlider(QWidget):
    """Compact labeled slider with live formatted value readout."""

    def __init__(
        self,
        title: str,
        minimum: float,
        maximum: float,
        step: float,
        fmt: str,
        on_change: Callable[[float], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._min = minimum
        self._step = step
        self._fmt = fmt
        self._on_change = on_change
        self._blocking = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(10)

        self._title = QLabel(title)
        self._title.setMinimumWidth(165)
        self._slider = QSlider(Qt.Orientation.Horizontal)
        steps = max(int(round((maximum - minimum) / step)), 1)
        self._slider.setRange(0, steps)
        self._value_lbl = QLabel("")
        self._value_lbl.setMinimumWidth(68)
        self._value_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._value_lbl.setStyleSheet('font-family: "Cascadia Code", Consolas, monospace; color: #00d4ff;')

        self._slider.valueChanged.connect(self._handle_change)

        layout.addWidget(self._title)
        layout.addWidget(self._slider, 1)
        layout.addWidget(self._value_lbl)

    def _handle_change(self, raw_idx: int) -> None:
        val = self._min + raw_idx * self._step
        self._value_lbl.setText(self._fmt.format(val))
        if not self._blocking:
            self._on_change(val)

    def set_title(self, title: str) -> None:
        self._title.setText(title)

    def set_value(self, value: float) -> None:
        self._blocking = True
        idx = int(round((value - self._min) / self._step))
        idx = max(self._slider.minimum(), min(self._slider.maximum(), idx))
        self._slider.setValue(idx)
        actual = self._min + idx * self._step
        self._value_lbl.setText(self._fmt.format(actual))
        self._blocking = False


class _UpdateDialog(QDialog):
    """Interactive release-notes viewer and 1-click self-updater dialog."""

    progress_updated = Signal(int, int)
    download_finished = Signal(str)
    download_failed = Signal(str)
    source_updated = Signal(bool, str)

    def __init__(
        self,
        info: UpdateInfo,
        on_skip: Callable[[str], None],
        on_restart_required: Callable[[], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._info = info
        self._on_skip = on_skip
        self._on_restart_required = on_restart_required
        self._cancel_event = threading.Event()
        self._busy = False

        self.setWindowTitle(t("upd_dlg_title", latest=info.latest_version))
        self.resize(620, 440)
        self.setStyleSheet(DARK_STUDIO_QSS)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        lbl_head = QLabel(t("upd_dlg_header", latest=info.latest_version, current=info.current_version))
        lbl_head.setStyleSheet("font-size: 14px; font-weight: 700; color: #00d4ff;")
        lay.addWidget(lbl_head)

        if info.install_mode in ("onedir", "portable") and info.asset_name:
            mb = info.asset_size_bytes / (1024 * 1024) if info.asset_size_bytes > 0 else 0.0
            meta_txt = t("upd_dlg_size", name=info.asset_name, mb=mb)
        else:
            meta_txt = t("upd_dlg_source")
        lbl_meta = QLabel(meta_txt)
        lbl_meta.setObjectName("HintLabel")
        lbl_meta.setWordWrap(True)
        lay.addWidget(lbl_meta)

        notes_box = QTextBrowser()
        notes_box.setOpenExternalLinks(True)
        notes_box.setMarkdown(info.release_notes or t("upd_dlg_no_notes"))
        lay.addWidget(notes_box, 1)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setVisible(False)
        lay.addWidget(self.progress)

        self.lbl_status = QLabel("")
        self.lbl_status.setObjectName("HintLabel")
        self.lbl_status.setVisible(False)
        lay.addWidget(self.lbl_status)

        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.btn_install = QPushButton(
            t("upd_btn_download")
            if (info.install_mode in ("onedir", "portable") and info.asset_url)
            else t("upd_btn_git_pull")
        )
        self.btn_install.setObjectName("PowerButton")
        self.btn_install.setProperty("running", "false")
        self.btn_install.clicked.connect(self._on_install_clicked)

        self.btn_github = QPushButton(t("upd_btn_github"))
        self.btn_github.clicked.connect(lambda: webbrowser.open(info.release_url))

        self.btn_skip = QPushButton(t("upd_btn_skip", ver=info.latest_version))
        self.btn_skip.clicked.connect(self._on_skip_clicked)

        self.btn_close = QPushButton(t("dlg_close"))
        self.btn_close.clicked.connect(self.reject)

        btns.addWidget(self.btn_install)
        btns.addWidget(self.btn_github)
        btns.addStretch(1)
        btns.addWidget(self.btn_skip)
        btns.addWidget(self.btn_close)
        lay.addLayout(btns)

        self.progress_updated.connect(self._on_progress)
        self.download_finished.connect(self._on_download_finished)
        self.download_failed.connect(self._on_download_failed)
        self.source_updated.connect(self._on_source_updated)

    def _on_skip_clicked(self) -> None:
        self._on_skip(self._info.latest_version)
        self.accept()

    def _on_install_clicked(self) -> None:
        if self._busy:
            return
        self._busy = True
        self._cancel_event.clear()
        self.btn_install.setEnabled(False)
        self.btn_skip.setEnabled(False)
        self.progress.setVisible(True)
        self.lbl_status.setVisible(True)

        if self._info.install_mode in ("onedir", "portable") and self._info.asset_url:
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
            self.lbl_status.setText(t("upd_downloading", latest=self._info.latest_version, mb_done=0.0, mb_total=0.0, pct=0))

            def _dl_worker() -> None:
                try:
                    path = download_update_asset(
                        self._info,
                        on_progress=lambda d, tot: self.progress_updated.emit(d, tot),
                        cancel_event=self._cancel_event,
                    )
                    self.download_finished.emit(str(path))
                except Exception as exc:
                    self.download_failed.emit(str(exc))

            threading.Thread(target=_dl_worker, daemon=True, name="penoisa-update-dl").start()
        else:
            self.progress.setRange(0, 0)
            self.lbl_status.setText(t("upd_installing"))

            def _git_worker() -> None:
                ok, msg = update_source_checkout()
                self.source_updated.emit(ok, msg)

            threading.Thread(target=_git_worker, daemon=True, name="penoisa-git-update").start()

    def _on_progress(self, done: int, total: int) -> None:
        mb_done = done / (1024 * 1024)
        mb_total = total / (1024 * 1024) if total > 0 else 0.0
        pct = int(min(100, round((done / total) * 100))) if total > 0 else 0
        self.progress.setValue(pct)
        self.lbl_status.setText(
            t("upd_downloading", latest=self._info.latest_version, mb_done=mb_done, mb_total=mb_total, pct=pct)
        )

    def _on_download_finished(self, path_str: str) -> None:
        self.progress.setValue(100)
        self.lbl_status.setText(t("upd_installing"))
        ok, detail = apply_downloaded_update(self._info, Path(path_str))
        if ok:
            self.accept()
            self._on_restart_required()
        else:
            self._on_download_failed(detail)

    def _on_download_failed(self, err: str) -> None:
        self._busy = False
        self.btn_install.setEnabled(True)
        self.btn_skip.setEnabled(True)
        self.progress.setVisible(False)
        self.lbl_status.setText(f"⚠ {err}")
        if not self._cancel_event.is_set():
            QMessageBox.warning(self, t("upd_failed_title"), err)

    def _on_source_updated(self, ok: bool, detail: str) -> None:
        self._busy = False
        self.progress.setRange(0, 100)
        self.progress.setVisible(False)
        self.btn_install.setEnabled(True)
        self.btn_skip.setEnabled(True)
        if ok:
            QMessageBox.information(
                self,
                t("upd_dlg_title", latest=self._info.latest_version),
                t("upd_source_done", latest=self._info.latest_version, detail=detail),
            )
            self.accept()
        else:
            self.lbl_status.setText(f"⚠ {detail}")
            QMessageBox.warning(self, t("upd_failed_title"), detail)

    def reject(self) -> None:
        self._cancel_event.set()
        super().reject()


class PenoisaMainWindow(QMainWindow):
    calibration_finished = Signal(object)
    voice_calibration_finished = Signal(object)
    test_recording_finished = Signal()
    test_playback_finished = Signal()
    update_check_finished = Signal(object, bool)

    def __init__(self, allow_autostart_engine: bool = True) -> None:
        super().__init__()
        self.setWindowTitle(f"PENOISA v{__version__} — Personal Noise Filtering & Audio Improvement")
        self.setMinimumSize(1020, 680)
        self.resize(1120, 725)
        self.setStyleSheet(DARK_STUDIO_QSS)
        self.setWindowIcon(create_app_icon(active=True))

        self.app_state: AppState = load_app_state()
        set_language(self.app_state.language)
        self.input_devices: list[AudioDeviceInfo] = []
        self.output_devices: list[AudioDeviceInfo] = []
        self.monitor_devices: list[AudioDeviceInfo] = []

        self.profile: PeripheralProfile = load_profile("default")
        self.output_profile: OutputProfile = load_output_profile()
        self.engine = PenoisaAudioEngine(
            profile=self.profile,
            sample_rate=self.app_state.sample_rate,
            block_size=self.app_state.block_size,
        )
        self.output_engine = PenoisaOutputEngine(
            profile=self.output_profile,
            sample_rate=self.app_state.sample_rate,
            block_size=self.app_state.block_size,
        )
        self._preset_buttons: dict[str, QPushButton] = {}
        self._out_preset_buttons: dict[str, QPushButton] = {}
        self._platform = detect_platform()
        self._integration_report = IntegrationReport()
        self._hotkeys = GlobalHotkeyManager(on_action=self._on_global_hotkey)
        self._ui_syncing = False
        self._quitting = False
        self._reconnecting = False
        self._transient_mascot_ticks = 0
        self._transient_mascot_msg = ""
        self._latest_update_info: UpdateInfo | None = None
        self._checking_updates = False

        self.calibration_finished.connect(self._on_calibration_done)
        self.voice_calibration_finished.connect(self._on_voice_calibration_done)
        self.test_recording_finished.connect(self._on_test_recording_done)
        self.test_playback_finished.connect(self._on_test_playback_done)
        self.update_check_finished.connect(self._on_update_check_done)

        self._build_ui()
        self._setup_tray()
        self._retranslate_ui()
        self._refresh_devices(initial=True)
        self._refresh_custom_presets_combo()
        self._register_global_hotkeys()

        # 30 FPS telemetry timer
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._update_telemetry)
        self._timer.start()

        # 2-second hot-plug / USB reconnect watchdog
        self._watchdog = QTimer(self)
        self._watchdog.setInterval(2000)
        self._watchdog.timeout.connect(self._check_hotplug_reconnect)
        self._watchdog.start()

        # Optional automatic engine startup on launch (skipped in headless unit tests)
        if allow_autostart_engine and self.app_state.auto_start_engine:
            QTimer.singleShot(450, self._auto_start_if_ready)

        # Silent background version check on startup (skipped in headless unit tests)
        if allow_autostart_engine and self.app_state.check_updates_on_startup:
            QTimer.singleShot(2500, lambda: self._check_updates_async(manual=False))

    # ------------------------------------------------------------------ UI Construction
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(10)

        # 1. Header bar (Neo-Winamp / WMP 2000s brushed metallic top deck)
        header_frame = QFrame()
        header_frame.setObjectName("HeaderBar")
        header = QHBoxLayout(header_frame)
        header.setContentsMargins(12, 8, 12, 8)
        header.setSpacing(8)
        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(7)
        lbl_title = QLabel("PENOISA")
        lbl_title.setObjectName("TitleLabel")
        self.lbl_version = QPushButton(f"v{__version__}")
        self.lbl_version.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lbl_version.setToolTip(t("tip_ver_badge", ver=__version__))
        self.lbl_version.setStyleSheet(
            'QPushButton { font-family: "Cascadia Code", Consolas, monospace; font-size: 11px; font-weight: 700; '
            "color: #00d4ff; background-color: #0c1926; border: 1px solid #1e4b6b; "
            "border-radius: 5px; padding: 1px 7px; } "
            "QPushButton:hover { border-color: #00d4ff; background-color: #12283d; }"
        )
        self.lbl_version.clicked.connect(lambda: self._check_updates_async(manual=True))
        title_row.addWidget(lbl_title)
        title_row.addWidget(self.lbl_version, alignment=Qt.AlignmentFlag.AlignVCenter)
        title_row.addStretch(1)
        self.lbl_sub = QLabel(t("subtitle"))
        self.lbl_sub.setObjectName("SubtitleLabel")
        title_box.addLayout(title_row)
        title_box.addWidget(self.lbl_sub)
        header.addLayout(title_box)
        header.addStretch(1)

        self.btn_discord = QPushButton("🔗 Discord / OBS")
        self.btn_discord.setToolTip("Diagnóstico de integração e guia de configuração para Discord, Meet e OBS")
        self.btn_discord.clicked.connect(self._show_discord_guide)

        self.btn_test5s = QPushButton("⏺ Testar 5s")
        self.btn_test5s.setToolTip("Grava 5 segundos da sua voz JÁ processada e toca no seu fone (como seus amigos te ouvem!)")
        self.btn_test5s.clicked.connect(self._on_test5s_clicked)

        self.btn_monitor = QPushButton("🎧 Monitor")
        self.btn_monitor.setObjectName("ToggleAccent")
        self.btn_monitor.setCheckable(True)
        self.btn_monitor.setToolTip("Envia o áudio processado ao vivo para o seu fone (mantenha desligado em calls no Discord)")
        self.btn_monitor.toggled.connect(self._on_monitor_toggled)

        self.btn_mute = QPushButton("🔇 Mute")
        self.btn_mute.setObjectName("BypassButton")
        self.btn_mute.setCheckable(True)
        self.btn_mute.setToolTip("Muta o microfone instantaneamente (atalho global: Ctrl+Alt+M)")
        self.btn_mute.toggled.connect(self._on_mute_toggled)

        self.btn_bypass = QPushButton("A/B Bypass")
        self.btn_bypass.setObjectName("BypassButton")
        self.btn_bypass.setCheckable(True)
        self.btn_bypass.setToolTip("Compara instantaneamente o áudio cru do microfone vs processado (Ctrl+Alt+B)")
        self.btn_bypass.toggled.connect(self._on_bypass_toggled)

        self.btn_power = QPushButton("▶ Iniciar Engine")
        self.btn_power.setObjectName("PowerButton")
        self.btn_power.setProperty("running", "false")
        self.btn_power.clicked.connect(self._toggle_engine)

        header.addWidget(self.btn_discord)
        header.addWidget(self.btn_test5s)
        header.addWidget(self.btn_monitor)
        header.addWidget(self.btn_mute)
        header.addWidget(self.btn_bypass)
        header.addWidget(self.btn_power)
        root.addWidget(header_frame)

        # 1b. Integration diagnostic alert banner (auto-shown if CABLE Output is disabled or mismatched)
        self.alert_banner = QFrame()
        self.alert_banner.setStyleSheet(
            "QFrame { background-color: #3b1d12; border: 1px solid #f59e0b; border-radius: 8px; }"
        )
        ab_lay = QHBoxLayout(self.alert_banner)
        ab_lay.setContentsMargins(12, 7, 12, 7)
        ab_lay.setSpacing(10)
        self.lbl_alert = QLabel("")
        self.lbl_alert.setWordWrap(True)
        self.lbl_alert.setStyleSheet("color: #fde68a; font-size: 12px; border: none; background: transparent;")
        self.btn_alert_action = QPushButton("Abrir Painel de Som")
        self.btn_alert_action.clicked.connect(self._on_alert_action)
        self._alert_action_id = ""
        ab_lay.addWidget(self.lbl_alert, 1)
        ab_lay.addWidget(self.btn_alert_action)
        self.alert_banner.setVisible(False)
        root.addWidget(self.alert_banner)

        # 1c. New version alert banner (auto-shown when a newer GitHub Release is available)
        self.update_banner = QFrame()
        self.update_banner.setStyleSheet(
            "QFrame { background-color: #0b2436; border: 1px solid #00d4ff; border-radius: 8px; }"
        )
        ub_lay = QHBoxLayout(self.update_banner)
        ub_lay.setContentsMargins(12, 6, 10, 6)
        ub_lay.setSpacing(8)
        self.lbl_update_banner = QLabel("")
        self.lbl_update_banner.setWordWrap(True)
        self.lbl_update_banner.setStyleSheet(
            "color: #bae6fd; font-size: 12px; font-weight: 600; border: none; background: transparent;"
        )
        self.btn_update_now = QPushButton(t("upd_btn_now"))
        self.btn_update_now.clicked.connect(self._show_update_dialog)
        self.btn_update_notes = QPushButton(t("upd_btn_notes"))
        self.btn_update_notes.clicked.connect(self._show_update_dialog)
        self.btn_update_dismiss = QPushButton("✕")
        self.btn_update_dismiss.setFixedWidth(28)
        self.btn_update_dismiss.clicked.connect(self._on_dismiss_update_banner)
        ub_lay.addWidget(self.lbl_update_banner, 1)
        ub_lay.addWidget(self.btn_update_now)
        ub_lay.addWidget(self.btn_update_notes)
        ub_lay.addWidget(self.btn_update_dismiss)
        self.update_banner.setVisible(False)
        root.addWidget(self.update_banner)

        # 2. Peripheral Routing & Calibration Card
        routing_card = QFrame()
        routing_card.setObjectName("Card")
        r_layout = QGridLayout(routing_card)
        r_layout.setContentsMargins(12, 10, 12, 10)
        r_layout.setHorizontalSpacing(12)
        r_layout.setVerticalSpacing(8)

        self._backend_tag = {
            "wasapi": "WASAPI 48 kHz",
            "pipewire": "PipeWire 48 kHz",
            "pulseaudio": "PulseAudio 48 kHz",
            "wslg-pulse": "WSL2 / WSLg PulseAudio 48 kHz",
            "alsa": "ALSA 48 kHz",
        }.get(self._platform.audio_backend, "48 kHz")
        self.lbl_routing_title = QLabel(t("sec_routing", backend=self._backend_tag))
        self.lbl_routing_title.setObjectName("SectionTitle")
        r_layout.addWidget(self.lbl_routing_title, 0, 0, 1, 3)

        self.btn_refresh = QPushButton(t("btn_refresh"))
        self.btn_refresh.setFixedWidth(108)
        self.btn_refresh.clicked.connect(lambda: self._refresh_devices(initial=False))
        r_layout.addWidget(self.btn_refresh, 0, 3, alignment=Qt.AlignmentFlag.AlignRight)

        self.lbl_mic_field = QLabel(t("lbl_mic"))
        r_layout.addWidget(self.lbl_mic_field, 1, 0)
        self.cmb_input = QComboBox()
        self.cmb_input.currentIndexChanged.connect(self._on_input_changed)
        r_layout.addWidget(self.cmb_input, 1, 1)

        self.lbl_out_field = QLabel(t("lbl_virt_out"))
        r_layout.addWidget(self.lbl_out_field, 1, 2)
        self.cmb_output = QComboBox()
        self.cmb_output.currentIndexChanged.connect(self._on_output_changed)
        r_layout.addWidget(self.cmb_output, 1, 3)

        self.lbl_mon_field = QLabel(t("lbl_mon_dev"))
        r_layout.addWidget(self.lbl_mon_field, 2, 0)
        self.cmb_monitor = QComboBox()
        self.cmb_monitor.currentIndexChanged.connect(self._on_monitor_dev_changed)
        r_layout.addWidget(self.cmb_monitor, 2, 1)

        cal_row = QHBoxLayout()
        cal_row.setSpacing(6)
        self.btn_calibrate = QPushButton("🎙 Calibrar Ruído da Sala (3s)")
        self.btn_calibrate.setToolTip("Fique em silêncio por 3 segundos para o PENOISA aprender o ruído específico deste microfone e ambiente")
        self.btn_calibrate.clicked.connect(self._on_calibrate_clicked)
        self.btn_learn_voice = QPushButton(t("btn_learn_voice"))
        self.btn_learn_voice.setToolTip("Fale normalmente por 4 segundos para o PENOISA aprender sua voz e bloquear crianças, TV e vozes extras ao fundo")
        self.btn_learn_voice.clicked.connect(self._on_learn_voice_clicked)
        self.cal_progress = QProgressBar()
        self.cal_progress.setRange(0, 100)
        self.cal_progress.setValue(0)
        self.cal_progress.setVisible(False)
        self.lbl_cal_status = QLabel("Não calibrado")
        self.lbl_cal_status.setObjectName("HintLabel")
        cal_row.addWidget(self.btn_calibrate)
        cal_row.addWidget(self.btn_learn_voice)
        cal_row.addWidget(self.cal_progress, 1)
        cal_row.addWidget(self.lbl_cal_status, 1)
        r_layout.addLayout(cal_row, 2, 2, 1, 2)

        r_layout.setColumnStretch(1, 2)
        r_layout.setColumnStretch(3, 2)
        root.addWidget(routing_card)

        # 3 & 4. Hero Studio Split: Live Reactive Mascot Stage (left) + Presets & Spectrum (right)
        hero_row = QHBoxLayout()
        hero_row.setSpacing(10)

        mascot_card = QFrame()
        mascot_card.setObjectName("Card")
        mc_lay = QVBoxLayout(mascot_card)
        mc_lay.setContentsMargins(2, 2, 2, 2)
        self.mascot_stage = MascotStageWidget()
        mc_lay.addWidget(self.mascot_stage)
        hero_row.addWidget(mascot_card)

        right_col = QVBoxLayout()
        right_col.setSpacing(10)

        # Quick Presets Soundboard Strip
        preset_card = QFrame()
        preset_card.setObjectName("Card")
        p_outer = QVBoxLayout(preset_card)
        p_outer.setContentsMargins(12, 8, 12, 10)
        p_outer.setSpacing(6)
        p_head = QHBoxLayout()
        self.lbl_soundboard = QLabel(t("sec_soundboard"))
        self.lbl_soundboard.setObjectName("SectionTitle")
        p_head.addWidget(self.lbl_soundboard)
        p_head.addStretch(1)

        self.cmb_custom_presets = QComboBox()
        self.cmb_custom_presets.setMinimumWidth(155)
        self.cmb_custom_presets.setToolTip("Seus presets personalizados salvos")
        self.cmb_custom_presets.activated.connect(self._on_custom_preset_selected)
        self.btn_save_preset = QPushButton("💾 + Salvar")
        self.btn_save_preset.setToolTip("Salvar os ajustes atuais como um novo preset personalizado")
        self.btn_save_preset.clicked.connect(self._on_save_custom_preset)
        self.btn_del_preset = QPushButton("🗑")
        self.btn_del_preset.setFixedWidth(34)
        self.btn_del_preset.setToolTip("Remover o preset personalizado selecionado")
        self.btn_del_preset.clicked.connect(self._on_delete_custom_preset)
        p_head.addWidget(self.cmb_custom_presets)
        p_head.addWidget(self.btn_save_preset)
        p_head.addWidget(self.btn_del_preset)
        p_outer.addLayout(p_head)

        p_grid = QGridLayout()
        p_grid.setHorizontalSpacing(7)
        p_grid.setVerticalSpacing(6)
        preset_names = list(BUILTIN_PRESETS.keys())
        for idx, name in enumerate(preset_names):
            icon_prefix = PRESET_ICONS.get(name, "🎛")
            btn = QPushButton(f"{icon_prefix} {name}")
            btn.setObjectName("PresetPad")
            btn.setProperty("active", "false")
            btn.setFixedHeight(32)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.clicked.connect(lambda checked=False, n=name: self._select_preset(n))
            self._preset_buttons[name] = btn
            if idx == len(preset_names) - 1 and idx % 4 == 0:
                p_grid.addWidget(btn, idx // 4, 0, 1, 4)
            else:
                p_grid.addWidget(btn, idx // 4, idx % 4)
        p_outer.addLayout(p_grid)
        preset_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        right_col.addWidget(preset_card)

        # Real-Time Winamp LED Spectrum & LCD Status Bar Card
        viz_card = QFrame()
        viz_card.setObjectName("Card")
        v_layout = QVBoxLayout(viz_card)
        v_layout.setContentsMargins(12, 8, 12, 8)
        v_layout.setSpacing(6)

        self.lbl_lcd_telemetry = QLabel(
            "48 kHz  │  LAT: -- ms  │  DSP: -- ms  │  NR: 0.0 dB  │  AEC: STANDBY  │  DIST: PERTO  │  STANDBY"
        )
        self.lbl_lcd_telemetry.setObjectName("LcdBar")
        v_layout.addWidget(self.lbl_lcd_telemetry)

        self.spectrum = DualSpectrumWidget()
        v_layout.addWidget(self.spectrum)

        meters_row = QHBoxLayout()
        meters_row.setSpacing(12)
        self.meter_in = LevelMeterBar("MIC")
        self.meter_out = LevelMeterBar("OUT")
        meters_row.addWidget(self.meter_in, 1)
        meters_row.addWidget(self.meter_out, 1)
        v_layout.addLayout(meters_row)
        right_col.addWidget(viz_card, 1)

        hero_row.addLayout(right_col, 1)
        root.addLayout(hero_row, 1)

        # 5. Collapsible "Configurações Avançadas" Drawer (hidden by default for clean compact Winamp deck!)
        self.btn_advanced_drawer = QPushButton(
            "⚙  Configurações Avançadas  ▸   (Denoise & AEC • Cadeia Vocal • Voice FX • Saída & AutoEQ • Sistema)"
        )
        self.btn_advanced_drawer.setObjectName("DrawerToggle")
        self.btn_advanced_drawer.setCheckable(True)
        self.btn_advanced_drawer.setChecked(False)
        self.btn_advanced_drawer.toggled.connect(self._on_advanced_drawer_toggled)
        root.addWidget(self.btn_advanced_drawer)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_denoise_tab(), "🛡 Denoise && AEC")
        self.tabs.addTab(self._build_voice_chain_tab(), "🎙 Cadeia Vocal")
        self.tabs.addTab(self._build_voice_fx_tab(), "🤖 Voice FX")
        self.tabs.addTab(self._build_output_tab(), "🔊 Saída && AutoEQ")
        self.tabs.addTab(self._build_system_tab(), "⚙ Sistema && Atalhos")
        self.tabs.setMinimumHeight(250)
        self.tabs.setVisible(False)
        root.addWidget(self.tabs)

        # Footer tip
        default_tip = (
            "Dica: no Discord, Meet ou OBS, selecione 'PENOISA_Virtual_Mic' como seu microfone."
            if self._platform.os_name == "linux"
            else "Dica: no Discord, Meet ou OBS, selecione 'CABLE Output (VB-Audio Virtual Cable)' como seu microfone."
        )
        self.lbl_footer = QLabel(default_tip)
        self.lbl_footer.setObjectName("HintLabel")
        root.addWidget(self.lbl_footer)

    def _build_denoise_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        w = QWidget()
        w.setStyleSheet("background: transparent;")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(7)

        row_be = QHBoxLayout()
        self.lbl_dn_engine = QLabel(t("lbl_denoiser_engine"))
        row_be.addWidget(self.lbl_dn_engine)
        self.cmb_denoiser = QComboBox()
        backend_labels = {
            "deepfilternet3": "DeepFilterNet 3 (48 kHz SOTA • CPU ONNX ~0.8 ms)",
            "rnnoise": "RNNoise (48 kHz Ultra-Leve + VAD Neural)",
            "spectral_gate": "Spectral Gate Adaptativo (Zero-ML)",
            "off": "Desligado (Somente Filtros DSP)",
        }
        for key in DenoiserManager.available_backends():
            self.cmb_denoiser.addItem(backend_labels.get(key, key), key)
        self.cmb_denoiser.currentIndexChanged.connect(self._on_denoiser_backend_changed)
        row_be.addWidget(self.cmb_denoiser, 1)
        lay.addLayout(row_be)

        self.sld_dn_strength = _LabeledSlider(
            "Força do Denoiser (Mix)", 0.0, 1.0, 0.02, "{:.0%}",
            lambda v: self._mutate_profile(lambda p: setattr(p.denoiser, "strength", v)),
        )
        self.sld_dn_atten = _LabeledSlider(
            "Atenuação Máx (DFNet3)", 6.0, 100.0, 2.0, "{:.0f} dB",
            lambda v: self._mutate_profile(lambda p: setattr(p.denoiser, "atten_lim_db", v)),
        )
        self.sld_input_gain = _LabeledSlider(
            "Ganho de Entrada (Trim)", -18.0, 24.0, 0.5, "{:+.1f} dB",
            lambda v: self._mutate_profile(lambda p: setattr(p, "input_gain_db", v)),
        )
        self.sld_mon_gain = _LabeledSlider(
            "Volume do Monitor Local", -30.0, 6.0, 1.0, "{:+.0f} dB",
            self._on_monitor_gain_changed,
        )
        self.sld_aec_strength = _LabeledSlider(
            "Força Anti-Vazamento (AEC)", 0.0, 1.0, 0.05, "{:.0%}",
            lambda v: self._mutate_profile(lambda p: setattr(p.denoiser, "aec_strength", v)),
        )
        lay.addWidget(self.sld_dn_strength)
        lay.addWidget(self.sld_dn_atten)
        lay.addWidget(self.sld_aec_strength)
        lay.addWidget(self.sld_input_gain)
        lay.addWidget(self.sld_mon_gain)

        checks = QHBoxLayout()
        self.chk_aec = QCheckBox("🛡 Cancelar Eco / Vazamento do Fone (AEC Loopback)")
        self.chk_aec.setToolTip(
            "Captura a referência dos alto-falantes/fone via WASAPI Loopback para impedir que outras pessoas se ouçam no seu microfone"
        )
        self.chk_aec.toggled.connect(
            lambda v: self._mutate_profile(lambda p: setattr(p.denoiser, "aec_enabled", v))
        )
        self.chk_notches = QCheckBox("Notch Filters calibrados (60 Hz / Ventoinha)")
        self.chk_notches.toggled.connect(
            lambda v: self._mutate_profile(lambda p: setattr(p.denoiser, "use_calibration_notches", v))
        )
        self.chk_preclean = QCheckBox("Pré-limpeza espectral da sala")
        self.chk_preclean.toggled.connect(
            lambda v: self._mutate_profile(lambda p: setattr(p.denoiser, "use_spectral_preclean", v))
        )
        checks.addWidget(self.chk_aec)
        checks.addWidget(self.chk_notches)
        checks.addWidget(self.chk_preclean)
        lay.addLayout(checks)

        sep_env = QFrame()
        sep_env.setFrameShape(QFrame.Shape.HLine)
        sep_env.setStyleSheet("color: #21262d; margin: 2px 0;")
        lay.addWidget(sep_env)

        env_head = QHBoxLayout()
        self.chk_env_shield = QCheckBox(t("chk_env_shield"))
        self.chk_env_shield.toggled.connect(
            lambda v: self._mutate_profile(lambda p: setattr(p.env_shield, "enabled", v))
        )
        self.lbl_vp_status = QLabel(t("vp_auto"))
        self.lbl_vp_status.setObjectName("HintLabel")
        self.btn_clear_voice = QPushButton(t("btn_clear_voice"))
        self.btn_clear_voice.setFixedHeight(25)
        self.btn_clear_voice.clicked.connect(self._on_clear_voiceprint)
        env_head.addWidget(self.chk_env_shield)
        env_head.addStretch(1)
        env_head.addWidget(self.lbl_vp_status)
        env_head.addWidget(self.btn_clear_voice)
        lay.addLayout(env_head)

        env_grid = QGridLayout()
        env_grid.setHorizontalSpacing(18)
        self.sld_env_voice = _LabeledSlider(
            t("sld_env_voice"), 0.0, 1.0, 0.05, "{:.0%}",
            lambda v: self._mutate_profile(lambda p: setattr(p.env_shield, "voice_isolation", v)),
        )
        self.sld_env_trans = _LabeledSlider(
            t("sld_env_trans"), 0.0, 1.0, 0.05, "{:.0%}",
            lambda v: self._mutate_profile(lambda p: setattr(p.env_shield, "transient_suppress", v)),
        )
        self.sld_env_traffic = _LabeledSlider(
            t("sld_env_traffic"), 0.0, 1.0, 0.05, "{:.0%}",
            lambda v: self._mutate_profile(lambda p: setattr(p.env_shield, "traffic_adapt", v)),
        )
        env_grid.addWidget(self.sld_env_voice, 0, 0)
        env_grid.addWidget(self.sld_env_trans, 0, 1)
        env_grid.addWidget(self.sld_env_traffic, 1, 0)
        lay.addLayout(env_grid)

        lay.addStretch(1)
        scroll.setWidget(w)
        return scroll

    def _build_voice_chain_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        w = QWidget()
        w.setStyleSheet("background: transparent;")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(6)

        # Studio Voice Restorer header bar (Precarious Mic -> Studio Quality)
        st_head = QHBoxLayout()
        self.chk_studio_enh = QCheckBox(t("chk_studio_enh"))
        self.chk_studio_enh.setToolTip(
            "De-Reverb espectral + Auto-EQ adaptativo + Calor Vocal + Ar de Estúdio + Multibanda para elevar qualquer microfone"
        )
        self.chk_studio_enh.toggled.connect(
            lambda v: self._mutate_profile(lambda p: setattr(p.studio_enhancer, "enabled", v))
        )
        self.btn_reset_tone = QPushButton(t("btn_reset_tone"))
        self.btn_reset_tone.setFixedHeight(26)
        self.btn_reset_tone.clicked.connect(self._on_reset_tone_profile)
        st_head.addWidget(self.chk_studio_enh)
        st_head.addStretch(1)
        st_head.addWidget(self.btn_reset_tone)
        lay.addLayout(st_head)

        st_grid = QGridLayout()
        st_grid.setHorizontalSpacing(18)
        self.sld_st_tone = _LabeledSlider(
            t("sld_st_tone"), 0.0, 1.0, 0.05, "{:.0%}",
            lambda v: self._mutate_profile(lambda p: setattr(p.studio_enhancer, "tone_match_amount", v)),
        )
        self.sld_st_dereverb = _LabeledSlider(
            t("sld_st_dereverb"), 0.0, 1.0, 0.05, "{:.0%}",
            lambda v: self._mutate_profile(lambda p: setattr(p.studio_enhancer, "dereverb_amount", v)),
        )
        self.sld_st_warmth = _LabeledSlider(
            t("sld_st_warmth"), 0.0, 1.0, 0.05, "{:.0%}",
            lambda v: self._mutate_profile(lambda p: setattr(p.studio_enhancer, "warmth_amount", v)),
        )
        self.sld_st_air = _LabeledSlider(
            t("sld_st_air"), 0.0, 1.0, 0.05, "{:.0%}",
            lambda v: self._mutate_profile(lambda p: setattr(p.studio_enhancer, "clarity_air_amount", v)),
        )
        self.sld_st_multiband = _LabeledSlider(
            t("sld_st_multiband"), 0.0, 1.0, 0.05, "{:.0%}",
            lambda v: self._mutate_profile(lambda p: setattr(p.studio_enhancer, "multiband_polish", v)),
        )
        st_grid.addWidget(self.sld_st_tone, 0, 0)
        st_grid.addWidget(self.sld_st_dereverb, 0, 1)
        st_grid.addWidget(self.sld_st_warmth, 1, 0)
        st_grid.addWidget(self.sld_st_air, 1, 1)
        st_grid.addWidget(self.sld_st_multiband, 2, 0)
        lay.addLayout(st_grid)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #21262d; margin: 2px 0;")
        lay.addWidget(sep)

        toggles = QHBoxLayout()
        self.chk_vc_enabled = QCheckBox("Ativar Cadeia Vocal")
        self.chk_vc_enabled.toggled.connect(
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_chain, "enabled", v))
        )
        self.chk_gate = QCheckBox("Noise Gate Suave")
        self.chk_gate.toggled.connect(
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_chain, "gate_enabled", v))
        )
        self.chk_comp = QCheckBox("Compressor Broadcast")
        self.chk_comp.toggled.connect(
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_chain, "compressor_enabled", v))
        )
        self.chk_dist = QCheckBox("🪑 Auto-Distância / Cadeira Deitada")
        self.chk_dist.setToolTip(
            "Compensa automaticamente volume, corpo vocal (proximidade) e som de sala quando você afasta do microfone"
        )
        self.chk_dist.toggled.connect(
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_chain, "distance_comp_enabled", v))
        )
        toggles.addWidget(self.chk_vc_enabled)
        toggles.addWidget(self.chk_gate)
        toggles.addWidget(self.chk_comp)
        toggles.addWidget(self.chk_dist)
        toggles.addStretch(1)
        lay.addLayout(toggles)

        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        self.sld_hpf = _LabeledSlider(
            "High-Pass (Corte Graves)", 20.0, 220.0, 5.0, "{:.0f} Hz",
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_chain, "hpf_hz", v)),
        )
        self.sld_low = _LabeledSlider(
            "EQ Graves (180 Hz)", -12.0, 12.0, 0.5, "{:+.1f} dB",
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_chain, "low_gain_db", v)),
        )
        self.sld_mid = _LabeledSlider(
            "EQ Presença (2.6 kHz)", -12.0, 12.0, 0.5, "{:+.1f} dB",
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_chain, "mid_gain_db", v)),
        )
        self.sld_high = _LabeledSlider(
            "EQ Brilho (8 kHz)", -12.0, 12.0, 0.5, "{:+.1f} dB",
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_chain, "high_gain_db", v)),
        )
        self.sld_deess = _LabeledSlider(
            "De-Esser (Sibilância)", 0.0, 1.0, 0.05, "{:.0%}",
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_chain, "deesser_amount", v)),
        )
        self.sld_gate_th = _LabeledSlider(
            "Gate Threshold", -75.0, -15.0, 1.0, "{:.0f} dB",
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_chain, "gate_threshold_db", v)),
        )
        self.sld_comp_th = _LabeledSlider(
            "Compressor Threshold", -45.0, -3.0, 1.0, "{:.0f} dB",
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_chain, "comp_threshold_db", v)),
        )
        self.sld_comp_ratio = _LabeledSlider(
            "Compressor Ratio", 1.0, 10.0, 0.2, "{:.1f}:1",
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_chain, "comp_ratio", v)),
        )
        self.sld_makeup = _LabeledSlider(
            "Makeup Gain (Volume)", -12.0, 18.0, 0.5, "{:+.1f} dB",
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_chain, "makeup_gain_db", v)),
        )
        self.sld_limiter = _LabeledSlider(
            "Limiter Ceiling", -6.0, -0.1, 0.1, "{:.1f} dB",
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_chain, "limiter_ceiling_db", v)),
        )
        self.sld_dist_boost = _LabeledSlider(
            "Auto-Distância Boost Máx", 0.0, 20.0, 1.0, "+{:.0f} dB",
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_chain, "distance_max_boost_db", v)),
        )
        self.sld_dist_prox = _LabeledSlider(
            "Restaurar Proximidade", 0.0, 1.0, 0.05, "{:.0%}",
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_chain, "distance_proximity_restore", v)),
        )

        left_sliders = (self.sld_hpf, self.sld_low, self.sld_mid, self.sld_high, self.sld_deess, self.sld_dist_boost)
        right_sliders = (self.sld_gate_th, self.sld_comp_th, self.sld_comp_ratio, self.sld_makeup, self.sld_limiter, self.sld_dist_prox)
        for i, s in enumerate(left_sliders):
            grid.addWidget(s, i, 0)
        for i, s in enumerate(right_sliders):
            grid.addWidget(s, i, 1)
        lay.addLayout(grid)
        lay.addStretch(1)
        scroll.setWidget(w)
        return scroll

    def _build_voice_fx_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)

        row_mode = QHBoxLayout()
        self.lbl_fx_mode_field = QLabel(t("lbl_fx_mode"))
        row_mode.addWidget(self.lbl_fx_mode_field)
        self.cmb_fx_mode = QComboBox()
        fx_modes = [
            ("clean", "Limpo (Natural / Transparente)"),
            ("studio", "Studio Broadcast (Exciter Harmônico Quente)"),
            ("radio", "Rádio / Walkie-Talkie / Piloto"),
            ("robot", "Robô / Androide (Ring Mod + Comb Metálico)"),
            ("cyborg", "Ciborgue Grave (Ring Mod + Drive + Pitch)"),
            ("megaphone", "Megafone (Drive Nasal)"),
            ("anime", "Anime Kawaii 🌸 (Voz Feminina Aguda + Shimmer)"),
            ("demon", "Demônio / Boss Final 😈 (Sub-Oitava + Caverna)"),
            ("space", "Astronauta / Apollo 🚀 (Capacete + Quindar Tone)"),
            ("cave", "Caverna / Eco Épico 🎤 (Multi-Tap Canyon)"),
            ("telephone", "Telefone Clássico (8-bit mu-law)"),
        ]
        for key, label in fx_modes:
            self.cmb_fx_mode.addItem(label, key)
        self.cmb_fx_mode.currentIndexChanged.connect(self._on_fx_mode_changed)
        row_mode.addWidget(self.cmb_fx_mode, 1)
        lay.addLayout(row_mode)

        self.sld_fx_mix = _LabeledSlider(
            "Mix do Efeito (Wet/Dry)", 0.0, 1.0, 0.02, "{:.0%}",
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_fx, "mix", v)),
        )
        self.sld_pitch = _LabeledSlider(
            "Pitch Shift (Semitons)", -12.0, 12.0, 0.5, "{:+.1f} st",
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_fx, "pitch_semitones", v)),
        )
        self.sld_radio_drive = _LabeledSlider(
            "Rádio / Megafone Drive", 0.0, 1.0, 0.02, "{:.0%}",
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_fx, "radio_drive", v)),
        )
        self.sld_radio_static = _LabeledSlider(
            "Rádio Estática / Chiado", 0.0, 1.0, 0.02, "{:.0%}",
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_fx, "radio_static", v)),
        )
        self.sld_robot_freq = _LabeledSlider(
            "Robô Ring-Mod Freq", 25.0, 200.0, 1.0, "{:.0f} Hz",
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_fx, "robot_freq_hz", v)),
        )
        self.sld_robot_metal = _LabeledSlider(
            "Robô Ressonância Metálica", 0.0, 1.0, 0.02, "{:.0%}",
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_fx, "robot_metallic", v)),
        )
        for s in (
            self.sld_fx_mix,
            self.sld_pitch,
            self.sld_radio_drive,
            self.sld_radio_static,
            self.sld_robot_freq,
            self.sld_robot_metal,
        ):
            lay.addWidget(s)

        self.chk_roger = QCheckBox("Ativar Roger Beep automático ao terminar de falar (Modo Rádio)")
        self.chk_roger.toggled.connect(
            lambda v: self._mutate_profile(lambda p: setattr(p.voice_fx, "radio_roger_beep", v))
        )
        lay.addWidget(self.chk_roger)
        lay.addStretch(1)
        return w

    def _build_output_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(8)

        # Routing + Power bar for Stereo Output Engine
        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        self.lbl_sys_cap_field = QLabel(t("lbl_sys_cap"))
        top_row.addWidget(self.lbl_sys_cap_field)
        self.cmb_sys_cap = QComboBox()
        self.cmb_sys_cap.currentIndexChanged.connect(self._on_sys_devices_changed)
        top_row.addWidget(self.cmb_sys_cap, 1)

        self.lbl_sys_play_field = QLabel(t("lbl_sys_play"))
        top_row.addWidget(self.lbl_sys_play_field)
        self.cmb_sys_play = QComboBox()
        self.cmb_sys_play.currentIndexChanged.connect(self._on_sys_devices_changed)
        top_row.addWidget(self.cmb_sys_play, 1)

        self.btn_out_power = QPushButton(t("btn_out_start"))
        self.btn_out_power.setObjectName("PowerButton")
        self.btn_out_power.setProperty("running", "false")
        self.btn_out_power.clicked.connect(self._toggle_output_engine)
        top_row.addWidget(self.btn_out_power)
        lay.addLayout(top_row)

        # AutoEQ Headphone / Speaker corrective curve selector
        aeq_row = QHBoxLayout()
        aeq_row.setSpacing(8)
        self.lbl_autoeq_field = QLabel(t("lbl_autoeq"))
        aeq_row.addWidget(self.lbl_autoeq_field)
        self.cmb_autoeq = QComboBox()
        for cname in BUILTIN_AUTOEQ_CURVES.keys():
            self.cmb_autoeq.addItem(cname, cname)
        self.cmb_autoeq.currentIndexChanged.connect(self._on_autoeq_changed)
        aeq_row.addWidget(self.cmb_autoeq, 1)
        self.btn_import_autoeq = QPushButton("📂 Importar AutoEQ (.txt)")
        self.btn_import_autoeq.setToolTip("Importa qualquer arquivo ParametricEQ.txt do AutoEQ.app ou Oratory1990")
        self.btn_import_autoeq.clicked.connect(self._on_import_autoeq)
        aeq_row.addWidget(self.btn_import_autoeq)
        lay.addLayout(aeq_row)

        # Output presets strip
        p_row = QHBoxLayout()
        p_row.setSpacing(6)
        for name in OUTPUT_PRESETS.keys():
            btn = QPushButton(name)
            btn.setObjectName("PresetPad")
            btn.setProperty("active", "false")
            btn.clicked.connect(lambda checked=False, n=name: self._select_output_preset(n))
            self._out_preset_buttons[name] = btn
            p_row.addWidget(btn)
        lay.addLayout(p_row)

        # Sliders grid
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        self.sld_out_sub = _LabeledSlider(
            "Sub-Bass (60 Hz)", -12.0, 12.0, 0.5, "{:+.1f} dB",
            lambda v: self._mutate_output_profile(lambda p: setattr(p, "sub_db", v)),
        )
        self.sld_out_kick = _LabeledSlider(
            "Kick / Punch (115 Hz)", -12.0, 12.0, 0.5, "{:+.1f} dB",
            lambda v: self._mutate_output_profile(lambda p: setattr(p, "kick_db", v)),
        )
        self.sld_out_mid = _LabeledSlider(
            "Médios (1 kHz)", -12.0, 12.0, 0.5, "{:+.1f} dB",
            lambda v: self._mutate_output_profile(lambda p: setattr(p, "mid_db", v)),
        )
        self.sld_out_pres = _LabeledSlider(
            "Presença (4 kHz)", -12.0, 12.0, 0.5, "{:+.1f} dB",
            lambda v: self._mutate_output_profile(lambda p: setattr(p, "presence_db", v)),
        )
        self.sld_out_air = _LabeledSlider(
            "Ar / Brilho (11 kHz)", -12.0, 12.0, 0.5, "{:+.1f} dB",
            lambda v: self._mutate_output_profile(lambda p: setattr(p, "air_db", v)),
        )
        self.sld_out_psy = _LabeledSlider(
            "Sub-Bass Psicoacústico", 0.0, 1.0, 0.02, "{:.0%}",
            lambda v: self._mutate_output_profile(lambda p: setattr(p, "psycho_bass", v)),
        )
        self.sld_out_width = _LabeledSlider(
            "Palco Estéreo (M/S)", 0.5, 1.8, 0.02, "{:.2f}x",
            lambda v: self._mutate_output_profile(lambda p: setattr(p, "stereo_width", v)),
        )
        self.sld_out_comp = _LabeledSlider(
            "Bus Punch Compressor", 0.0, 1.0, 0.02, "{:.0%}",
            lambda v: self._mutate_output_profile(lambda p: setattr(p, "punch_comp", v)),
        )
        self.sld_out_gain = _LabeledSlider(
            "Ganho de Saída", -12.0, 12.0, 0.5, "{:+.1f} dB",
            lambda v: self._mutate_output_profile(lambda p: setattr(p, "output_gain_db", v)),
        )
        self.chk_bass_mono = QCheckBox("Bass Mono (<130 Hz no centro p/ impacto máximo)")
        self.chk_bass_mono.toggled.connect(
            lambda v: self._mutate_output_profile(lambda p: setattr(p, "bass_mono", v))
        )

        left_s = (self.sld_out_sub, self.sld_out_kick, self.sld_out_mid, self.sld_out_pres, self.sld_out_air)
        right_s = (self.sld_out_psy, self.sld_out_width, self.sld_out_comp, self.sld_out_gain)
        for i, s in enumerate(left_s):
            grid.addWidget(s, i, 0)
        for i, s in enumerate(right_s):
            grid.addWidget(s, i, 1)
        grid.addWidget(self.chk_bass_mono, 4, 1)
        lay.addLayout(grid)

        self.lbl_output_hint = QLabel(t("hint_output"))
        self.lbl_output_hint.setObjectName("HintLabel")
        self.lbl_output_hint.setWordWrap(True)
        lay.addWidget(self.lbl_output_hint)
        lay.addStretch(1)
        return w

    def _build_system_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        head_row = QHBoxLayout()
        self.lbl_sys_section = QLabel(t("sec_daily"))
        self.lbl_sys_section.setObjectName("SectionTitle")
        head_row.addWidget(self.lbl_sys_section)
        head_row.addStretch(1)

        self.lbl_lang_field = QLabel(t("lbl_language"))
        self.cmb_language = QComboBox()
        self.cmb_language.setMinimumWidth(190)
        for code, label in SUPPORTED_LANGUAGES:
            self.cmb_language.addItem(label, code)
        idx_l = self.cmb_language.findData(self.app_state.language)
        if idx_l >= 0:
            self.cmb_language.setCurrentIndex(idx_l)
        self.cmb_language.currentIndexChanged.connect(self._on_language_changed)
        head_row.addWidget(self.lbl_lang_field)
        head_row.addWidget(self.cmb_language)
        lay.addLayout(head_row)

        checks_row = QHBoxLayout()
        self.chk_autostart_eng = QCheckBox(t("chk_autostart_eng"))
        self.chk_autostart_eng.setChecked(self.app_state.auto_start_engine)
        self.chk_autostart_eng.toggled.connect(self._on_autostart_engine_toggled)

        self.chk_os_startup = QCheckBox(t("chk_os_startup"))
        self.chk_os_startup.setChecked(is_autostart_enabled())
        self.chk_os_startup.toggled.connect(self._on_os_startup_toggled)

        self.chk_auto_update = QCheckBox(t("chk_auto_update"))
        self.chk_auto_update.setChecked(self.app_state.check_updates_on_startup)
        self.chk_auto_update.toggled.connect(self._on_auto_update_toggled)

        checks_row.addWidget(self.chk_autostart_eng)
        checks_row.addWidget(self.chk_os_startup)
        checks_row.addWidget(self.chk_auto_update)
        checks_row.addStretch(1)
        lay.addLayout(checks_row)

        btn_row = QHBoxLayout()
        self.btn_shortcut = QPushButton(t("btn_shortcut"))
        self.btn_shortcut.clicked.connect(self._on_create_shortcut)
        self.btn_export = QPushButton(t("btn_export"))
        self.btn_export.clicked.connect(self._on_export_presets)
        self.btn_import = QPushButton(t("btn_import"))
        self.btn_import.clicked.connect(self._on_import_presets)
        self.btn_check_updates = QPushButton(t("btn_check_updates"))
        self.btn_check_updates.clicked.connect(lambda: self._check_updates_async(manual=True))
        self.lbl_update_status = QLabel("")
        self.lbl_update_status.setObjectName("HintLabel")
        btn_row.addWidget(self.btn_shortcut)
        btn_row.addWidget(self.btn_export)
        btn_row.addWidget(self.btn_import)
        btn_row.addWidget(self.btn_check_updates)
        btn_row.addWidget(self.lbl_update_status)
        btn_row.addStretch(1)
        lay.addLayout(btn_row)

        hk_row = QHBoxLayout()
        self.chk_hotkeys = QCheckBox(t("chk_hotkeys"))
        self.chk_hotkeys.setChecked(self.app_state.hotkeys_enabled)
        self.chk_hotkeys.toggled.connect(self._on_hotkeys_toggled)
        self.lbl_hk_status = QLabel("")
        self.lbl_hk_status.setObjectName("HintLabel")
        hk_row.addWidget(self.chk_hotkeys)
        hk_row.addWidget(self.lbl_hk_status)
        hk_row.addStretch(1)
        lay.addLayout(hk_row)

        hk_card = QFrame()
        hk_card.setObjectName("Card")
        hk_grid = QGridLayout(hk_card)
        hk_grid.setContentsMargins(12, 8, 12, 8)
        hk_grid.setHorizontalSpacing(22)
        hk_grid.setVerticalSpacing(4)
        self._hk_action_labels: list[tuple[str, QLabel]] = []
        for idx, hk in enumerate(DEFAULT_HOTKEYS):
            lbl_k = QLabel(hk.label)
            lbl_k.setStyleSheet('font-family: "Cascadia Code", Consolas, monospace; color: #00d4ff; font-weight: 700;')
            lbl_a = QLabel("")
            self._hk_action_labels.append((hk.action, lbl_a))
            hk_grid.addWidget(lbl_k, idx % 4, (idx // 4) * 2)
            hk_grid.addWidget(lbl_a, idx % 4, (idx // 4) * 2 + 1)
        lay.addWidget(hk_card)
        lay.addStretch(1)
        return w

    # ------------------------------------------------------------------ System Tray
    def _setup_tray(self) -> None:
        self.tray = QSystemTrayIcon(create_app_icon(active=False), self)
        menu = QMenu()

        self.act_tray_show = QAction(t("tray_open"), self)
        self.act_tray_show.triggered.connect(self._restore_from_tray)
        menu.addAction(self.act_tray_show)

        self.act_tray_bypass = QAction(t("tray_bypass"), self)
        self.act_tray_bypass.setCheckable(True)
        self.act_tray_bypass.triggered.connect(lambda checked: self.btn_bypass.setChecked(checked))
        menu.addAction(self.act_tray_bypass)

        self.tray_presets_menu = menu.addMenu(t("tray_presets"))
        self._tray_preset_actions: dict[str, QAction] = {}
        for pname in BUILTIN_PRESETS.keys():
            pa = QAction(preset_display_name(pname), self)
            pa.triggered.connect(lambda checked=False, n=pname: self._select_preset(n))
            self.tray_presets_menu.addAction(pa)
            self._tray_preset_actions[pname] = pa

        menu.addSeparator()
        self.act_tray_updates = QAction(t("tray_check_updates"), self)
        self.act_tray_updates.triggered.connect(lambda: (self._restore_from_tray(), self._check_updates_async(manual=True)))
        menu.addAction(self.act_tray_updates)

        self.act_tray_quit = QAction(t("tray_quit"), self)
        self.act_tray_quit.triggered.connect(self._quit_app)
        menu.addAction(self.act_tray_quit)

        self.tray.setContextMenu(menu)
        self.tray.setToolTip(f"PENOISA v{__version__} — Audio Engine")
        self.tray.activated.connect(self._on_tray_activated)
        self.tray.show()

    def _on_language_changed(self) -> None:
        if self._ui_syncing:
            return
        code = self.cmb_language.currentData()
        if not code:
            return
        self.app_state.language = set_language(code)
        save_app_state(self.app_state)
        self._retranslate_ui()
        self._sync_ui_from_profile()

    def _retranslate_ui(self) -> None:
        """Apply active language across every widget, preset button, tab, slider, and tray item live."""
        self.lbl_sub.setText(t("subtitle"))
        self.btn_discord.setText(t("btn_discord"))
        if not self.engine.is_recording_test:
            self.btn_test5s.setText(t("btn_test5s"))
        self.btn_monitor.setText(t("btn_monitor"))
        self.btn_mute.setText(t("btn_muted") if self.profile.muted else t("btn_mute"))
        self.btn_bypass.setText(t("btn_bypass"))
        self.btn_power.setText(t("btn_stop") if self.engine.is_running else t("btn_start"))

        self.lbl_routing_title.setText(t("sec_routing", backend=self._backend_tag))
        self.btn_refresh.setText(t("btn_refresh"))
        self.lbl_mic_field.setText(t("lbl_mic"))
        self.lbl_out_field.setText(t("lbl_virt_out"))
        self.lbl_mon_field.setText(t("lbl_mon_dev"))
        self.btn_calibrate.setText(t("btn_calibrate"))
        self.btn_learn_voice.setText(t("btn_learn_voice"))

        self.lbl_soundboard.setText(t("sec_soundboard"))
        self.btn_save_preset.setText(t("btn_save_preset"))
        if self.cmb_custom_presets.count() > 0:
            self.cmb_custom_presets.setItemText(0, t("cmb_my_presets"))
        for pname, btn in self._preset_buttons.items():
            icon_prefix = PRESET_ICONS.get(pname, "🎛")
            btn.setText(f"{icon_prefix} {preset_display_name(pname)}")

        self.btn_advanced_drawer.setText(
            t("drawer_open") if self.btn_advanced_drawer.isChecked() else t("drawer_closed")
        )
        self.tabs.setTabText(0, t("tab_denoise"))
        self.tabs.setTabText(1, t("tab_voice"))
        self.tabs.setTabText(2, t("tab_fx"))
        self.tabs.setTabText(3, t("tab_output"))
        self.tabs.setTabText(4, t("tab_system"))

        # Denoise tab
        self.lbl_dn_engine.setText(t("lbl_denoiser_engine"))
        be_keys = {"deepfilternet3": "be_df3", "rnnoise": "be_rnnoise", "spectral_gate": "be_sg", "off": "be_off"}
        for i in range(self.cmb_denoiser.count()):
            k = self.cmb_denoiser.itemData(i)
            if k in be_keys:
                self.cmb_denoiser.setItemText(i, t(be_keys[k]))
        self.sld_dn_strength.set_title(t("sld_dn_strength"))
        self.sld_dn_atten.set_title(t("sld_dn_atten"))
        self.sld_aec_strength.set_title(t("sld_aec_strength"))
        self.sld_input_gain.set_title(t("sld_input_gain"))
        self.sld_mon_gain.set_title(t("sld_mon_gain"))
        self.chk_aec.setText(t("chk_aec"))
        self.chk_notches.setText(t("chk_notches"))
        self.chk_preclean.setText(t("chk_preclean"))
        self.chk_env_shield.setText(t("chk_env_shield"))
        self.btn_clear_voice.setText(t("btn_clear_voice"))
        self.sld_env_voice.set_title(t("sld_env_voice"))
        self.sld_env_trans.set_title(t("sld_env_trans"))
        self.sld_env_traffic.set_title(t("sld_env_traffic"))

        # Voice Chain tab
        self.chk_studio_enh.setText(t("chk_studio_enh"))
        self.btn_reset_tone.setText(t("btn_reset_tone"))
        self.sld_st_tone.set_title(t("sld_st_tone"))
        self.sld_st_dereverb.set_title(t("sld_st_dereverb"))
        self.sld_st_warmth.set_title(t("sld_st_warmth"))
        self.sld_st_air.set_title(t("sld_st_air"))
        self.sld_st_multiband.set_title(t("sld_st_multiband"))
        self.chk_vc_enabled.setText(t("chk_vc_enabled"))
        self.chk_gate.setText(t("chk_gate"))
        self.chk_comp.setText(t("chk_comp"))
        self.chk_dist.setText(t("chk_dist"))
        self.sld_hpf.set_title(t("sld_hpf"))
        self.sld_low.set_title(t("sld_low"))
        self.sld_mid.set_title(t("sld_mid"))
        self.sld_high.set_title(t("sld_high"))
        self.sld_deess.set_title(t("sld_deess"))
        self.sld_gate_th.set_title(t("sld_gate_th"))
        self.sld_comp_th.set_title(t("sld_comp_th"))
        self.sld_comp_ratio.set_title(t("sld_comp_ratio"))
        self.sld_makeup.set_title(t("sld_makeup"))
        self.sld_limiter.set_title(t("sld_limiter"))
        self.sld_dist_boost.set_title(t("sld_dist_boost"))
        self.sld_dist_prox.set_title(t("sld_dist_prox"))

        # Voice FX tab
        self.lbl_fx_mode_field.setText(t("lbl_fx_mode"))
        fx_keys = {
            "clean": "fx_clean",
            "studio": "fx_studio",
            "radio": "fx_radio",
            "robot": "fx_robot",
            "cyborg": "fx_cyborg",
            "megaphone": "fx_megaphone",
            "anime": "fx_anime",
            "demon": "fx_demon",
            "space": "fx_space",
            "cave": "fx_cave",
            "telephone": "fx_telephone",
        }
        for i in range(self.cmb_fx_mode.count()):
            k = self.cmb_fx_mode.itemData(i)
            if k in fx_keys:
                self.cmb_fx_mode.setItemText(i, t(fx_keys[k]))
        self.sld_fx_mix.set_title(t("sld_fx_mix"))
        self.sld_pitch.set_title(t("sld_pitch"))
        self.sld_radio_drive.set_title(t("sld_radio_drive"))
        self.sld_radio_static.set_title(t("sld_radio_static"))
        self.sld_robot_freq.set_title(t("sld_robot_freq"))
        self.sld_robot_metal.set_title(t("sld_robot_metal"))
        self.chk_roger.setText(t("chk_roger"))

        # Output & AutoEQ tab
        self.lbl_sys_cap_field.setText(t("lbl_sys_cap"))
        self.lbl_sys_play_field.setText(t("lbl_sys_play"))
        self.btn_out_power.setText(t("btn_out_stop") if self.output_engine.is_running else t("btn_out_start"))
        self.lbl_autoeq_field.setText(t("lbl_autoeq"))
        for i in range(self.cmb_autoeq.count()):
            if self.cmb_autoeq.itemData(i) == "Desligado (Flat)":
                self.cmb_autoeq.setItemText(i, t("autoeq_off"))
        self.btn_import_autoeq.setText(t("btn_import_autoeq"))
        for oname, obtn in self._out_preset_buttons.items():
            obtn.setText(output_preset_display_name(oname))
        self.sld_out_sub.set_title(t("sld_out_sub"))
        self.sld_out_kick.set_title(t("sld_out_kick"))
        self.sld_out_mid.set_title(t("sld_out_mid"))
        self.sld_out_pres.set_title(t("sld_out_pres"))
        self.sld_out_air.set_title(t("sld_out_air"))
        self.sld_out_psy.set_title(t("sld_out_psy"))
        self.sld_out_width.set_title(t("sld_out_width"))
        self.sld_out_comp.set_title(t("sld_out_comp"))
        self.sld_out_gain.set_title(t("sld_out_gain"))
        self.chk_bass_mono.setText(t("chk_bass_mono"))
        self.lbl_output_hint.setText(t("hint_output"))

        # System & Hotkeys tab
        self.lbl_sys_section.setText(t("sec_daily"))
        self.lbl_lang_field.setText(t("lbl_language"))
        self.chk_autostart_eng.setText(t("chk_autostart_eng"))
        self.chk_os_startup.setText(t("chk_os_startup"))
        self.chk_auto_update.setText(t("chk_auto_update"))
        self.btn_shortcut.setText(t("btn_shortcut"))
        self.btn_export.setText(t("btn_export"))
        self.btn_import.setText(t("btn_import"))
        self.btn_check_updates.setText(t("btn_check_updates"))
        self.btn_update_now.setText(t("upd_btn_now"))
        self.btn_update_notes.setText(t("upd_btn_notes"))
        self.lbl_version.setToolTip(t("tip_ver_badge", ver=__version__))
        if self._latest_update_info and self._latest_update_info.update_available:
            self.lbl_update_banner.setText(
                t(
                    "upd_banner",
                    latest=self._latest_update_info.latest_version,
                    current=self._latest_update_info.current_version,
                )
            )
        self.chk_hotkeys.setText(t("chk_hotkeys"))
        for act, lbl in self._hk_action_labels:
            if act.startswith("preset:"):
                lbl.setText(f"→ {preset_display_name(act.split(':', 1)[1])}")
            elif act == "toggle:bypass":
                lbl.setText(t("btn_bypass"))
            elif act == "toggle:mute":
                lbl.setText(t("btn_mute"))

        # Tooltips
        self.btn_discord.setToolTip(t("tip_discord"))
        self.btn_test5s.setToolTip(t("tip_test5s"))
        self.btn_monitor.setToolTip(t("tip_monitor"))
        self.btn_mute.setToolTip(t("tip_mute"))
        self.btn_bypass.setToolTip(t("tip_bypass"))
        self.btn_calibrate.setToolTip(t("tip_calibrate"))
        self.cmb_custom_presets.setToolTip(t("tip_custom_presets"))
        self.btn_save_preset.setToolTip(t("tip_save_preset"))
        self.btn_del_preset.setToolTip(t("tip_del_preset"))
        self.chk_aec.setToolTip(t("tip_aec"))
        self.chk_dist.setToolTip(t("tip_dist"))
        self.btn_import_autoeq.setToolTip(t("tip_import_autoeq"))

        # Hotkey status label
        self._update_hotkey_status_label()

        # Footer, Mascot, Spectrum, Tray
        if self._integration_report.mic_routing_ready:
            self.lbl_footer.setText(
                t("footer_ready_linux") if self._platform.os_name == "linux" else t("footer_ready_win")
            )
        else:
            self.lbl_footer.setText(t("footer_linux") if self._platform.os_name == "linux" else t("footer_win"))
        self.mascot_stage.retranslate()
        self.spectrum.update()
        if not self.engine.is_running:
            self.lbl_lcd_telemetry.setText(
                f"48 kHz  │  LAT: -- ms  │  DSP: -- ms  │  NR: 0.0 dB  │  AEC: {t('state_standby')}  │  DIST: {t('dist_near')}  │  {t('state_standby')}"
            )

        self.act_tray_show.setText(t("tray_open"))
        self.act_tray_bypass.setText(t("tray_bypass"))
        self.tray_presets_menu.setTitle(t("tray_presets"))
        for pname, pa in self._tray_preset_actions.items():
            pa.setText(preset_display_name(pname))
        self.act_tray_updates.setText(t("tray_check_updates"))
        self.act_tray_quit.setText(t("tray_quit"))

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self._restore_from_tray()

    def _restore_from_tray(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _quit_app(self) -> None:
        self._quitting = True
        self._hotkeys.unregister_all(QApplication.instance())
        self.engine.stop()
        self.output_engine.stop()
        save_profile(self.profile)
        save_output_profile(self.output_profile)
        save_app_state(self.app_state)
        self.tray.hide()
        QApplication.quit()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._quitting or not QSystemTrayIcon.isSystemTrayAvailable():
            self._hotkeys.unregister_all(QApplication.instance())
            self.engine.stop()
            self.output_engine.stop()
            save_profile(self.profile)
            save_output_profile(self.output_profile)
            save_app_state(self.app_state)
            event.accept()
            return
        event.ignore()
        self.hide()
        self.tray.showMessage(
            t("tray_bg_title"),
            t("tray_bg_msg"),
            QSystemTrayIcon.MessageIcon.Information,
            2500,
        )

    # ------------------------------------------------------------------ Devices & Profiles
    def _refresh_devices(self, initial: bool = False) -> None:
        was_running = self.engine.is_running
        if was_running:
            self.engine.stop()

        self._ui_syncing = True
        self.input_devices = list_input_devices(wasapi_only=True)
        self.output_devices = list_output_devices(wasapi_only=True)
        self.monitor_devices = list_monitor_devices(wasapi_only=True)

        self.cmb_input.clear()
        for d in self.input_devices:
            tag = " [Virtual]" if d.is_virtual else ""
            self.cmb_input.addItem(f"{d.name}{tag} ({d.max_input_channels}ch)", d.name)

        self.cmb_output.clear()
        for d in self.output_devices:
            tag = " [Virtual ★]" if "cable input" in d.name.lower() else (" [Virtual]" if d.is_virtual else "")
            self.cmb_output.addItem(f"{d.name}{tag}", d.name)

        self.cmb_monitor.clear()
        for d in self.monitor_devices:
            self.cmb_monitor.addItem(d.name, d.name)

        # Populate Output (Music/System) tab dropdowns
        self.cmb_sys_cap.clear()
        virtual_caps = [d for d in self.input_devices if d.is_virtual]
        for d in virtual_caps or self.input_devices:
            self.cmb_sys_cap.addItem(f"{d.name} ({d.max_input_channels}ch)", d.name)

        self.cmb_sys_play.clear()
        for d in self.monitor_devices:
            self.cmb_sys_play.addItem(d.name, d.name)

        # Pick persisted or smart defaults (Fifine + VB-Cable + Realtek Speakers)
        in_dev = find_device_by_name(self.input_devices, self.app_state.input_device) or pick_default_input(self.input_devices)
        out_dev = find_device_by_name(self.output_devices, self.app_state.output_device) or pick_default_virtual_output(self.output_devices)
        mon_dev = find_device_by_name(self.monitor_devices, self.app_state.monitor_device) or pick_default_monitor_output(self.monitor_devices)

        if in_dev:
            idx = self.cmb_input.findData(in_dev.name)
            if idx >= 0:
                self.cmb_input.setCurrentIndex(idx)
            self.app_state.input_device = in_dev.name
            self.profile = load_profile(in_dev.name)
            # Always start cleanly in Studio Cristalino (keeping learned room calibration intact)
            if initial and self.app_state.always_start_studio:
                apply_preset(self.profile, "Studio Cristalino")
                self.profile.muted = False
                self.profile.bypass = False
                save_profile(self.profile)
            elif self.profile.preset_name in ("Fifine Studio Cristalino", "Webcam Limpeza Máxima", ""):
                self.profile.preset_name = "Studio Cristalino"
                save_profile(self.profile)
        if out_dev:
            idx = self.cmb_output.findData(out_dev.name)
            if idx >= 0:
                self.cmb_output.setCurrentIndex(idx)
            self.app_state.output_device = out_dev.name
        if mon_dev:
            idx = self.cmb_monitor.findData(mon_dev.name)
            if idx >= 0:
                self.cmb_monitor.setCurrentIndex(idx)
            self.app_state.monitor_device = mon_dev.name
            idx_play = self.cmb_sys_play.findData(self.app_state.sys_playback_device or mon_dev.name)
            if idx_play >= 0:
                self.cmb_sys_play.setCurrentIndex(idx_play)
        if self.app_state.sys_capture_device:
            idx_cap = self.cmb_sys_cap.findData(self.app_state.sys_capture_device)
            if idx_cap >= 0:
                self.cmb_sys_cap.setCurrentIndex(idx_cap)

        self._ui_syncing = False
        self.engine.update_profile(self.profile)
        self.engine.set_monitor(self.app_state.monitor_enabled, self.app_state.monitor_gain_db)
        self._sync_ui_from_profile()
        self._sync_output_ui()
        self._run_integration_check()
        save_app_state(self.app_state)

        if was_running:
            self._start_engine()

    def _sync_ui_from_profile(self) -> None:
        self._ui_syncing = True
        p = self.profile

        self.btn_bypass.setChecked(p.bypass)
        self.act_tray_bypass.setChecked(p.bypass)
        self.btn_mute.setChecked(p.muted)
        self.btn_mute.setText(t("btn_muted") if p.muted else t("btn_mute"))
        self.btn_monitor.setChecked(self.app_state.monitor_enabled)

        # Highlight active preset button
        for name, btn in self._preset_buttons.items():
            btn.setProperty("active", "true" if name == p.preset_name else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        # Denoiser tab
        idx = self.cmb_denoiser.findData(p.denoiser.backend)
        if idx >= 0:
            self.cmb_denoiser.setCurrentIndex(idx)
        self.sld_dn_strength.set_value(p.denoiser.strength)
        self.sld_dn_atten.set_value(p.denoiser.atten_lim_db)
        self.sld_aec_strength.set_value(p.denoiser.aec_strength)
        self.sld_input_gain.set_value(p.input_gain_db)
        self.sld_mon_gain.set_value(self.app_state.monitor_gain_db)
        self.chk_aec.setChecked(p.denoiser.aec_enabled)
        self.chk_notches.setChecked(p.denoiser.use_calibration_notches)
        self.chk_preclean.setChecked(p.denoiser.use_spectral_preclean)
        self.chk_env_shield.setChecked(p.env_shield.enabled)
        self.sld_env_voice.set_value(p.env_shield.voice_isolation)
        self.sld_env_trans.set_value(p.env_shield.transient_suppress)
        self.sld_env_traffic.set_value(p.env_shield.traffic_adapt)
        if p.voiceprint.calibrated:
            self.lbl_vp_status.setText(t("vp_done", f0=p.voiceprint.f0_hz))
            self.lbl_vp_status.setStyleSheet("color: #56d364; font-size: 11px;")
        else:
            self.lbl_vp_status.setText(t("vp_auto"))
            self.lbl_vp_status.setStyleSheet("color: #8b949e; font-size: 11px;")

        # Voice Chain tab
        se = p.studio_enhancer
        self.chk_studio_enh.setChecked(se.enabled)
        self.sld_st_tone.set_value(se.tone_match_amount)
        self.sld_st_dereverb.set_value(se.dereverb_amount)
        self.sld_st_warmth.set_value(se.warmth_amount)
        self.sld_st_air.set_value(se.clarity_air_amount)
        self.sld_st_multiband.set_value(se.multiband_polish)

        vc = p.voice_chain
        self.chk_vc_enabled.setChecked(vc.enabled)
        self.chk_gate.setChecked(vc.gate_enabled)
        self.chk_comp.setChecked(vc.compressor_enabled)
        self.chk_dist.setChecked(vc.distance_comp_enabled)
        self.sld_hpf.set_value(vc.hpf_hz)
        self.sld_low.set_value(vc.low_gain_db)
        self.sld_mid.set_value(vc.mid_gain_db)
        self.sld_high.set_value(vc.high_gain_db)
        self.sld_deess.set_value(vc.deesser_amount)
        self.sld_gate_th.set_value(vc.gate_threshold_db)
        self.sld_comp_th.set_value(vc.comp_threshold_db)
        self.sld_comp_ratio.set_value(vc.comp_ratio)
        self.sld_makeup.set_value(vc.makeup_gain_db)
        self.sld_limiter.set_value(vc.limiter_ceiling_db)
        self.sld_dist_boost.set_value(vc.distance_max_boost_db)
        self.sld_dist_prox.set_value(vc.distance_proximity_restore)

        # Voice FX tab
        fx = p.voice_fx
        idx = self.cmb_fx_mode.findData(fx.mode)
        if idx >= 0:
            self.cmb_fx_mode.setCurrentIndex(idx)
        self.sld_fx_mix.set_value(fx.mix)
        self.sld_pitch.set_value(fx.pitch_semitones)
        self.sld_radio_drive.set_value(fx.radio_drive)
        self.sld_radio_static.set_value(fx.radio_static)
        self.sld_robot_freq.set_value(fx.robot_freq_hz)
        self.sld_robot_metal.set_value(fx.robot_metallic)
        self.chk_roger.setChecked(fx.radio_roger_beep)

        # Calibration status badge
        cal = p.calibration
        if cal.calibrated:
            notches_str = (
                ", ".join(f"{f:.0f} Hz" for f in cal.notch_freqs_hz)
                if cal.notch_freqs_hz
                else t("cal_no_peaks")
            )
            self.lbl_cal_status.setText(t("cal_done", floor=cal.noise_floor_db, notches=notches_str))
            self.lbl_cal_status.setStyleSheet("color: #56d364; font-size: 11px;")
        else:
            self.lbl_cal_status.setText(t("cal_not_done"))
            self.lbl_cal_status.setStyleSheet("color: #8b949e; font-size: 11px;")

        self._ui_syncing = False

    def _mutate_profile(self, fn: Callable[[PeripheralProfile], None]) -> None:
        if self._ui_syncing:
            return
        fn(self.profile)
        self.engine.update_profile(self.profile)
        save_profile(self.profile)

    # ------------------------------------------------------------------ Integration & Output Engine
    def _run_integration_check(self) -> None:
        self._integration_report = diagnose_integration(
            input_devices=self.input_devices,
            output_devices=self.output_devices,
        )
        critical = [i for i in self._integration_report.issues if i.severity in ("error", "warning")]
        if critical:
            top = critical[0]
            self.lbl_alert.setText(f"⚠ {top.title} — {top.detail}")
            self._alert_action_id = top.action_id
            self.btn_alert_action.setText(top.action_label or t("btn_view_guide"))
            self.btn_alert_action.setVisible(True)
            self.alert_banner.setVisible(True)
        else:
            self.alert_banner.setVisible(False)
            if self._integration_report.mic_routing_ready:
                self.lbl_footer.setText(
                    t("footer_ready_linux") if self._platform.os_name == "linux" else t("footer_ready_win")
                )

    def _on_alert_action(self) -> None:
        if self._alert_action_id == "open_recording":
            open_system_sound_panel("recording")
        elif self._alert_action_id == "open_playback":
            open_system_sound_panel("playback")
        elif self._alert_action_id == "setup_linux_virtual":
            self._create_linux_virtual_devices()
        else:
            self._show_discord_guide()

    def _create_linux_virtual_devices(self) -> None:
        res = setup_linux_virtual_devices(sample_rate=self.app_state.sample_rate)
        if res.error:
            QMessageBox.warning(self, "PENOISA Linux", f"Não foi possível criar dispositivos virtuais:\n{res.error}")
        else:
            QMessageBox.information(
                self,
                "PENOISA Linux",
                "Dispositivos virtuais criados no PipeWire/PulseAudio:\n"
                "• PENOISA_Virtual_Mic (selecione no Discord/OBS/Meet)\n"
                "• PENOISA_Music_Enhancer (saída para Música Eletrônica)",
            )
        self._refresh_devices(initial=False)

    def _show_discord_guide(self) -> None:
        self._run_integration_check()
        dlg = QDialog(self)
        dlg.setWindowTitle(t("dlg_guide_title"))
        dlg.resize(670, 540)
        dlg.setStyleSheet(DARK_STUDIO_QSS)
        lay = QVBoxLayout(dlg)

        status_lines = []
        if self._integration_report.mic_routing_ready:
            status_lines.append("<span style='color:#56d364;'><b>✓ Roteamento de microfone pronto!</b></span>")
        else:
            status_lines.append("<span style='color:#f59e0b;'><b>⚠ Ação pendente no sistema:</b></span>")
        for issue in self._integration_report.issues:
            color = "#f85149" if issue.severity == "error" else ("#fbbf24" if issue.severity == "warning" else "#79c0ff")
            status_lines.append(f"<span style='color:{color};'>• <b>{issue.title}</b>: {issue.detail}</span>")

        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)
        browser.setHtml(
            f"<div style='padding:6px;'>{'<br>'.join(status_lines)}<hr>{get_integration_guide_html()}</div>"
        )
        lay.addWidget(browser, 1)

        btns = QHBoxLayout()
        if self._platform.os_name == "linux":
            b_virt = QPushButton("⚡ Criar Dispositivos Virtuais")
            b_virt.clicked.connect(lambda: (self._create_linux_virtual_devices(), dlg.accept(), self._show_discord_guide()))
            b_mix = QPushButton("Abrir Mixer (pavucontrol)")
            b_mix.clicked.connect(lambda: open_system_sound_panel("recording"))
            btns.addWidget(b_virt)
            btns.addWidget(b_mix)
        else:
            b_rec = QPushButton("Abrir Aba Gravação (mmsys.cpl)")
            b_rec.clicked.connect(lambda: open_system_sound_panel("recording"))
            b_play = QPushButton("Abrir Aba Reprodução (mmsys.cpl)")
            b_play.clicked.connect(lambda: open_system_sound_panel("playback"))
            btns.addWidget(b_rec)
            btns.addWidget(b_play)

        b_recheck = QPushButton(t("dlg_recheck"))
        b_recheck.clicked.connect(lambda: (self._refresh_devices(initial=False), dlg.accept(), self._show_discord_guide()))
        b_close = QPushButton(t("dlg_close"))
        b_close.clicked.connect(dlg.accept)
        btns.addWidget(b_recheck)
        btns.addStretch(1)
        btns.addWidget(b_close)
        lay.addLayout(btns)
        dlg.exec()

    def _sync_output_ui(self) -> None:
        self._ui_syncing = True
        op = self.output_profile
        for name, btn in self._out_preset_buttons.items():
            btn.setProperty("active", "true" if name == op.preset_name else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        self.sld_out_sub.set_value(op.sub_db)
        self.sld_out_kick.set_value(op.kick_db)
        self.sld_out_mid.set_value(op.mid_db)
        self.sld_out_pres.set_value(op.presence_db)
        self.sld_out_air.set_value(op.air_db)
        self.sld_out_psy.set_value(op.psycho_bass)
        self.sld_out_width.set_value(op.stereo_width)
        self.sld_out_comp.set_value(op.punch_comp)
        self.sld_out_gain.set_value(op.output_gain_db)
        self.chk_bass_mono.setChecked(op.bass_mono)
        if op.autoeq_custom_path:
            custom_label = f"📂 {op.autoeq_name}"
            idx_c = self.cmb_autoeq.findData(op.autoeq_name)
            if idx_c < 0:
                self.cmb_autoeq.addItem(custom_label, op.autoeq_name)
                idx_c = self.cmb_autoeq.count() - 1
            self.cmb_autoeq.setCurrentIndex(idx_c)
        else:
            idx_a = self.cmb_autoeq.findData(op.autoeq_name)
            if idx_a >= 0:
                self.cmb_autoeq.setCurrentIndex(idx_a)
        self._ui_syncing = False

    def _on_autoeq_changed(self) -> None:
        if self._ui_syncing:
            return
        name = self.cmb_autoeq.currentData()
        if not name:
            return
        self.output_profile.autoeq_name = name
        if name in BUILTIN_AUTOEQ_CURVES:
            self.output_profile.autoeq_custom_path = ""
        self.output_engine.update_profile(self.output_profile)
        save_output_profile(self.output_profile)

    def _on_import_autoeq(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Importar arquivo AutoEQ (.txt)", "", "AutoEQ / Equalizer APO (*.txt);;Todos (*.*)"
        )
        if not path:
            return
        try:
            curve = parse_autoeq_file(path)
            if not curve.bands:
                QMessageBox.warning(self, "AutoEQ", "Nenhuma banda paramétrica válida encontrada neste arquivo.")
                return
            self.output_profile.autoeq_name = curve.name
            self.output_profile.autoeq_custom_path = path
            self.output_engine.update_profile(self.output_profile)
            save_output_profile(self.output_profile)
            self._sync_output_ui()
            QMessageBox.information(
                self, "AutoEQ Importado", f"Curva '{curve.name}' carregada ({len(curve.bands)} bandas, preamp {curve.preamp_db:+.1f} dB)."
            )
        except Exception as exc:
            QMessageBox.critical(self, "Erro AutoEQ", f"Falha ao ler arquivo AutoEQ:\n{exc}")

    # ------------------------------------------------------------------ Custom Presets, Hotkeys, 5s Test, Auto-Reconnect
    def _set_mascot_flash(self, msg: str, seconds: float = 3.0) -> None:
        self._transient_mascot_msg = msg
        self._transient_mascot_ticks = int(seconds * 30)

    def _refresh_custom_presets_combo(self) -> None:
        self._ui_syncing = True
        self.cmb_custom_presets.clear()
        customs = load_custom_presets()
        self.cmb_custom_presets.addItem(t("cmb_my_presets"), "")
        for name in sorted(customs.keys()):
            self.cmb_custom_presets.addItem(f"⭐ {name}", name)
        self._ui_syncing = False

    def _on_custom_preset_selected(self) -> None:
        if self._ui_syncing:
            return
        name = self.cmb_custom_presets.currentData()
        if name:
            self._select_preset(name)
            self._set_mascot_flash(t("flash_preset_loaded", name=name))

    def _on_save_custom_preset(self) -> None:
        name, ok = QInputDialog.getText(
            self, t("dlg_save_preset_title"), t("dlg_save_preset_prompt")
        )
        if not ok or not name.strip():
            return
        clean = name.strip()
        save_profile_as_custom_preset(self.profile, clean)
        self.profile.preset_name = clean
        save_profile(self.profile)
        self._refresh_custom_presets_combo()
        idx = self.cmb_custom_presets.findData(clean)
        if idx >= 0:
            self.cmb_custom_presets.setCurrentIndex(idx)
        self._set_mascot_flash(t("flash_preset_saved", name=clean))

    def _on_delete_custom_preset(self) -> None:
        name = self.cmb_custom_presets.currentData()
        if not name:
            QMessageBox.information(self, "Presets", t("tip_custom_presets"))
            return
        delete_custom_preset(name)
        self._refresh_custom_presets_combo()
        self._set_mascot_flash(t("flash_preset_deleted", name=name))

    def _on_export_presets(self) -> None:
        customs = load_custom_presets()
        if not customs:
            QMessageBox.information(self, "Exportar", "Você ainda não salvou presets personalizados.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Exportar Presets PENOISA", "penoisa_presets.json", "JSON (*.json)")
        if path:
            import json
            from pathlib import Path
            Path(path).write_text(json.dumps(customs, indent=2, ensure_ascii=False), encoding="utf-8")
            QMessageBox.information(self, "Exportar", f"{len(customs)} preset(s) exportado(s) para:\n{path}")

    def _on_import_presets(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Importar Presets PENOISA", "", "JSON (*.json)")
        if not path:
            return
        try:
            import json
            from pathlib import Path
            incoming = json.loads(Path(path).read_text(encoding="utf-8"))
            if not isinstance(incoming, dict):
                raise ValueError("Formato JSON inválido.")
            cur = load_custom_presets()
            cur.update(incoming)
            save_custom_presets(cur)
            self._refresh_custom_presets_combo()
            QMessageBox.information(self, "Importar", f"{len(incoming)} preset(s) importado(s) com sucesso!")
        except Exception as exc:
            QMessageBox.critical(self, "Erro ao importar", str(exc))

    def _on_mute_toggled(self, checked: bool) -> None:
        if self._ui_syncing:
            return
        self.profile.muted = checked
        self.engine.update_profile(self.profile)
        save_profile(self.profile)
        self.btn_mute.setText(t("btn_muted") if checked else t("btn_mute"))

    def _on_test5s_clicked(self) -> None:
        if self.engine.is_recording_test:
            return
        if not self.engine.is_running:
            self._start_engine()
            if not self.engine.is_running:
                return
        self.btn_test5s.setEnabled(False)
        self.btn_test5s.setText(t("btn_recording_5s"))
        self.engine.start_test_recording(
            seconds=5.0,
            on_complete=lambda _clip: self.test_recording_finished.emit(),
        )

    def _on_test_recording_done(self) -> None:
        self.btn_test5s.setText(t("btn_playing_5s"))
        self._set_mascot_flash(t("flash_replay"), seconds=5.0)
        mon_dev = find_device_by_name(self.monitor_devices, self.cmb_monitor.currentData() or "")
        ok = self.engine.play_test_recording(
            monitor_dev=mon_dev,
            on_done=lambda: self.test_playback_finished.emit(),
        )
        if not ok:
            self._on_test_playback_done()

    def _on_test_playback_done(self) -> None:
        self.btn_test5s.setEnabled(True)
        self.btn_test5s.setText(t("btn_test5s"))

    def _update_hotkey_status_label(self) -> None:
        if self._platform.os_name == "windows":
            count = getattr(self, "_registered_hotkey_count", 0)
            self.lbl_hk_status.setText(
                t("hk_active", count=count, total=len(DEFAULT_HOTKEYS))
                if self.app_state.hotkeys_enabled
                else t("hk_disabled")
            )
        else:
            self.lbl_hk_status.setText(t("hk_linux_note"))

    def _register_global_hotkeys(self) -> None:
        app = QApplication.instance()
        if app is None:
            return
        self._registered_hotkey_count = self._hotkeys.register_all(
            app, int(self.winId()), enabled=self.app_state.hotkeys_enabled
        )
        self._update_hotkey_status_label()

    def _on_global_hotkey(self, action: str) -> None:
        if action.startswith("preset:"):
            pname = action.split(":", 1)[1]
            self._select_preset(pname)
            self._set_mascot_flash(t("flash_hk_preset", name=preset_display_name(pname)))
        elif action == "toggle:bypass":
            self.btn_bypass.toggle()
            self._set_mascot_flash(t("flash_hk_bypass"))
        elif action == "toggle:mute":
            self.btn_mute.toggle()
            self._set_mascot_flash(t("flash_hk_muted") if self.profile.muted else t("flash_hk_unmuted"))

    def _on_hotkeys_toggled(self, checked: bool) -> None:
        self.app_state.hotkeys_enabled = checked
        save_app_state(self.app_state)
        self._register_global_hotkeys()

    def _on_autostart_engine_toggled(self, checked: bool) -> None:
        self.app_state.auto_start_engine = checked
        save_app_state(self.app_state)

    def _on_auto_update_toggled(self, checked: bool) -> None:
        self.app_state.check_updates_on_startup = checked
        save_app_state(self.app_state)

    def _check_updates_async(self, manual: bool = False) -> None:
        if self._checking_updates:
            return
        self._checking_updates = True
        self.btn_check_updates.setEnabled(False)
        if manual:
            self.lbl_update_status.setText(t("upd_checking"))
            self.lbl_update_status.setStyleSheet("color: #79c0ff; font-size: 11px;")

        def _worker() -> None:
            info = check_for_updates(current_version=__version__)
            self.update_check_finished.emit(info, manual)

        threading.Thread(target=_worker, daemon=True, name="penoisa-update-check").start()

    def _on_update_check_done(self, info: UpdateInfo, manual: bool) -> None:
        self._checking_updates = False
        self.btn_check_updates.setEnabled(True)
        self._latest_update_info = info

        if info.error:
            if manual:
                self.lbl_update_status.setText(t("upd_check_err", err=info.error))
                self.lbl_update_status.setStyleSheet("color: #f59e0b; font-size: 11px;")
            return

        if info.update_available:
            self.lbl_update_banner.setText(
                t("upd_banner", latest=info.latest_version, current=info.current_version)
            )
            self.lbl_version.setStyleSheet(
                'QPushButton { font-family: "Cascadia Code", Consolas, monospace; font-size: 11px; font-weight: 700; '
                "color: #4ade80; background-color: #0b2618; border: 1px solid #22c55e; "
                "border-radius: 5px; padding: 1px 7px; } "
                "QPushButton:hover { border-color: #4ade80; background-color: #123b25; }"
            )
            self.lbl_update_status.setText(f"🚀 v{info.latest_version}")
            self.lbl_update_status.setStyleSheet("color: #4ade80; font-size: 11px; font-weight: 700;")

            skipped = (not manual) and (self.app_state.skipped_update_version == info.latest_version)
            if not skipped:
                self.update_banner.setVisible(True)
                if not manual and QSystemTrayIcon.isSystemTrayAvailable() and self.tray.isVisible():
                    self.tray.showMessage(
                        t("upd_tray_title", latest=info.latest_version),
                        t("upd_tray_msg", latest=info.latest_version, current=info.current_version),
                        QSystemTrayIcon.MessageIcon.Information,
                        4500,
                    )
            if manual:
                self._show_update_dialog()
        else:
            self.update_banner.setVisible(False)
            self.lbl_update_status.setText(t("upd_up_to_date", ver=info.current_version))
            self.lbl_update_status.setStyleSheet("color: #56d364; font-size: 11px;")
            if manual:
                self._set_mascot_flash(t("upd_up_to_date", ver=info.current_version), seconds=3.5)

    def _on_dismiss_update_banner(self) -> None:
        self.update_banner.setVisible(False)

    def _on_skip_update_version(self, version: str) -> None:
        self.app_state.skipped_update_version = version
        save_app_state(self.app_state)
        self.update_banner.setVisible(False)

    def _show_update_dialog(self) -> None:
        if self._latest_update_info is None or not self._latest_update_info.update_available:
            self._check_updates_async(manual=True)
            return
        dlg = _UpdateDialog(
            info=self._latest_update_info,
            on_skip=self._on_skip_update_version,
            on_restart_required=self._quit_app,
            parent=self,
        )
        dlg.exec()

    def _on_os_startup_toggled(self, checked: bool) -> None:
        ok, msg = set_autostart(checked)
        if not ok:
            QMessageBox.warning(self, "Inicialização", msg)
            self.chk_os_startup.blockSignals(True)
            self.chk_os_startup.setChecked(is_autostart_enabled())
            self.chk_os_startup.blockSignals(False)
        else:
            self._set_mascot_flash(f"🚀 {msg}")

    def _on_create_shortcut(self) -> None:
        ok, msg = create_desktop_shortcut()
        if ok:
            QMessageBox.information(self, "Atalho Criado", msg)
        else:
            QMessageBox.warning(self, "Atalho", msg)

    def _auto_start_if_ready(self) -> None:
        if not self.engine.is_running and self.input_devices and self.output_devices:
            try:
                self._start_engine()
            except Exception:
                pass

    def _check_hotplug_reconnect(self) -> None:
        if self._reconnecting or not self.engine.is_running:
            return
        if not self.engine.needs_reconnect(stall_timeout_sec=2.8):
            return
        self._reconnecting = True
        try:
            self.engine.stop()
            self._refresh_devices(initial=False)
            in_dev = find_device_by_name(self.input_devices, self.app_state.input_device) or pick_default_input(self.input_devices)
            out_dev = find_device_by_name(self.output_devices, self.app_state.output_device) or pick_default_virtual_output(self.output_devices)
            mon_dev = find_device_by_name(self.monitor_devices, self.app_state.monitor_device) or pick_default_monitor_output(self.monitor_devices)
            if in_dev and out_dev:
                self.engine.start(input_dev=in_dev, output_dev=out_dev, monitor_dev=mon_dev)
                self._update_power_button(True)
                self._set_mascot_flash(t("flash_reconnected"), seconds=4.0)
        except Exception:
            self._update_power_button(False)
        finally:
            self._reconnecting = False

    def _mutate_output_profile(self, fn: Callable[[OutputProfile], None]) -> None:
        if self._ui_syncing:
            return
        fn(self.output_profile)
        self.output_profile.bypass = False
        self.output_engine.update_profile(self.output_profile)
        save_output_profile(self.output_profile)

    def _select_output_preset(self, preset_name: str) -> None:
        apply_output_preset(self.output_profile, preset_name)
        self.output_engine.update_profile(self.output_profile)
        save_output_profile(self.output_profile)
        self._sync_output_ui()

    def _on_sys_devices_changed(self) -> None:
        if self._ui_syncing:
            return
        self.app_state.sys_capture_device = self.cmb_sys_cap.currentData() or ""
        self.app_state.sys_playback_device = self.cmb_sys_play.currentData() or ""
        save_app_state(self.app_state)
        if self.output_engine.is_running:
            self._start_output_engine()

    def _toggle_output_engine(self) -> None:
        if self.output_engine.is_running:
            self.output_engine.stop()
            self._update_out_power_button(False)
        else:
            self._start_output_engine()

    def _start_output_engine(self) -> None:
        cap = find_device_by_name(self.input_devices, self.cmb_sys_cap.currentData() or "")
        play = find_device_by_name(self.monitor_devices, self.cmb_sys_play.currentData() or "")
        if cap is None or play is None:
            QMessageBox.warning(self, "PENOISA Saída", "Selecione uma captura virtual e uma saída física válidas.")
            return
        # Guard against audio feedback loop when Mic engine is already feeding the same VB-Cable
        mic_out = (self.cmb_output.currentData() or "").lower()
        if self.engine.is_running and "vb-audio" in mic_out and "vb-audio" in cap.name.lower() and "cable" in cap.name.lower():
            QMessageBox.warning(
                self,
                "Conflito de Cabo Virtual (Anti-Loop)",
                "O VB-Audio Virtual Cable já está em uso pelo Pipeline de Microfone.\n\n"
                "Usar o mesmo cabo na Saída de Música criaria loop de áudio.\n"
                "Opções:\n"
                "1) Pare o Pipeline de Microfone se quiser testar música agora; ou\n"
                "2) Instale um 2º cabo virtual (VB-Cable A+B ou Hi-Fi Cable) para rodar Microfone + Música simultaneamente.",
            )
            return
        try:
            self.output_engine.start(capture_dev=cap, playback_dev=play)
            self._update_out_power_button(True)
        except Exception as exc:
            self._update_out_power_button(False)
            QMessageBox.critical(self, "Erro na Saída Estéreo", f"Não foi possível iniciar o stream de saída:\n{exc}")

    def _update_out_power_button(self, running: bool) -> None:
        self.btn_out_power.setText(t("btn_out_stop") if running else t("btn_out_start"))
        self.btn_out_power.setProperty("running", "true" if running else "false")
        self.btn_out_power.style().unpolish(self.btn_out_power)
        self.btn_out_power.style().polish(self.btn_out_power)

    # ------------------------------------------------------------------ Event Handlers
    def _on_input_changed(self) -> None:
        if self._ui_syncing:
            return
        name = self.cmb_input.currentData()
        if not name:
            return
        save_profile(self.profile)
        self.app_state.input_device = name
        self.profile = load_profile(name)
        self.engine.update_profile(self.profile)
        self._sync_ui_from_profile()
        save_app_state(self.app_state)
        if self.engine.is_running:
            self._start_engine()

    def _on_output_changed(self) -> None:
        if self._ui_syncing:
            return
        name = self.cmb_output.currentData()
        if not name:
            return
        self.app_state.output_device = name
        save_app_state(self.app_state)
        if self.engine.is_running:
            self._start_engine()

    def _on_monitor_dev_changed(self) -> None:
        if self._ui_syncing:
            return
        name = self.cmb_monitor.currentData()
        if not name:
            return
        self.app_state.monitor_device = name
        save_app_state(self.app_state)
        if self.engine.is_running:
            self._start_engine()

    def _on_monitor_toggled(self, checked: bool) -> None:
        self.app_state.monitor_enabled = checked
        self.engine.set_monitor(checked, self.app_state.monitor_gain_db)
        save_app_state(self.app_state)

    def _on_monitor_gain_changed(self, gain_db: float) -> None:
        if self._ui_syncing:
            return
        self.app_state.monitor_gain_db = gain_db
        self.engine.set_monitor(self.app_state.monitor_enabled, gain_db)
        save_app_state(self.app_state)

    def _on_bypass_toggled(self, checked: bool) -> None:
        self.act_tray_bypass.setChecked(checked)
        if self._ui_syncing:
            return
        self.profile.bypass = checked
        self.engine.update_profile(self.profile)
        save_profile(self.profile)

    def _on_denoiser_backend_changed(self) -> None:
        if self._ui_syncing:
            return
        key = self.cmb_denoiser.currentData()
        if key:
            self.profile.denoiser.backend = key
            self.engine.update_profile(self.profile)
            save_profile(self.profile)

    def _on_fx_mode_changed(self) -> None:
        if self._ui_syncing:
            return
        key = self.cmb_fx_mode.currentData()
        if key:
            self.profile.voice_fx.mode = key
            self.engine.update_profile(self.profile)
            save_profile(self.profile)

    def _on_reset_tone_profile(self) -> None:
        self.engine.reset_tone_profile()
        self._set_mascot_flash(t("flash_tone_reset"), seconds=3.5)

    def _select_preset(self, preset_name: str) -> None:
        apply_preset(self.profile, preset_name)
        self.engine.update_profile(self.profile)
        save_profile(self.profile)
        self._sync_ui_from_profile()

    def _toggle_engine(self) -> None:
        if self.engine.is_running:
            self.engine.stop()
            self._update_power_button(False)
        else:
            self._start_engine()

    def _start_engine(self) -> None:
        in_dev = find_device_by_name(self.input_devices, self.cmb_input.currentData() or "")
        out_dev = find_device_by_name(self.output_devices, self.cmb_output.currentData() or "")
        mon_dev = find_device_by_name(self.monitor_devices, self.cmb_monitor.currentData() or "")
        if in_dev is None or out_dev is None:
            QMessageBox.warning(self, "PENOISA", "Selecione um microfone de entrada e uma saída virtual válidos.")
            return
        try:
            self.btn_power.setText(t("btn_loading"))
            self.btn_power.setEnabled(False)
            QApplication.processEvents()
            self.engine.start(input_dev=in_dev, output_dev=out_dev, monitor_dev=mon_dev)
            self._update_power_button(True)
        except Exception as exc:
            self._update_power_button(False)
            QMessageBox.critical(
                self,
                "Erro ao iniciar áudio WASAPI",
                f"Não foi possível iniciar o stream de áudio:\n{exc}\n\n"
                "Verifique se os dispositivos estão em 48000 Hz e não estão bloqueados em modo exclusivo.",
            )
        finally:
            self.btn_power.setEnabled(True)

    def _update_power_button(self, running: bool) -> None:
        self.btn_power.setText(t("btn_stop") if running else t("btn_start"))
        self.btn_power.setProperty("running", "true" if running else "false")
        self.btn_power.style().unpolish(self.btn_power)
        self.btn_power.style().polish(self.btn_power)
        self.tray.setIcon(create_app_icon(active=running))

    def _on_calibrate_clicked(self) -> None:
        if not self.engine.is_running:
            self._start_engine()
            if not self.engine.is_running:
                return
        self.btn_calibrate.setEnabled(False)
        self.cal_progress.setValue(0)
        self.cal_progress.setVisible(True)
        self.lbl_cal_status.setText(t("cal_silence"))
        self.lbl_cal_status.setStyleSheet("color: #f59e0b; font-size: 11px;")
        self.engine.start_calibration(
            seconds=3.0,
            on_complete=lambda cal: self.calibration_finished.emit(cal),
        )

    def _on_calibration_done(self, cal: NoiseCalibration) -> None:
        self.btn_calibrate.setEnabled(True)
        self.cal_progress.setVisible(False)
        self.profile.calibration = cal
        self.engine.update_profile(self.profile)
        save_profile(self.profile)
        self._sync_ui_from_profile()

    def _on_learn_voice_clicked(self) -> None:
        if self.engine.is_calibrating or self.engine.is_calibrating_voice:
            return
        if not self.engine.is_running:
            self._start_engine()
            if not self.engine.is_running:
                return
        self.btn_learn_voice.setEnabled(False)
        self.cal_progress.setValue(0)
        self.cal_progress.setVisible(True)
        self.lbl_cal_status.setText(t("vp_talk"))
        self.lbl_cal_status.setStyleSheet("color: #00d4ff; font-size: 11px;")
        self.engine.start_voice_calibration(
            seconds=4.0,
            on_complete=lambda vp: self.voice_calibration_finished.emit(vp),
        )

    def _on_voice_calibration_done(self, vp: VoiceprintCalibration) -> None:
        self.btn_learn_voice.setEnabled(True)
        self.cal_progress.setVisible(False)
        if vp.calibrated:
            self.profile.voiceprint = vp
            self.engine.update_profile(self.profile)
            save_profile(self.profile)
            self._set_mascot_flash(t("flash_vp_saved", f0=vp.f0_hz), seconds=4.0)
        else:
            self._set_mascot_flash(t("vp_failed"), seconds=4.0)
        self._sync_ui_from_profile()

    def _on_clear_voiceprint(self) -> None:
        self.profile.voiceprint = VoiceprintCalibration()
        self.engine.update_profile(self.profile)
        save_profile(self.profile)
        self._sync_ui_from_profile()
        self._set_mascot_flash(t("flash_vp_cleared"), seconds=3.5)

    # ------------------------------------------------------------------ Telemetry Loop
    def _current_mascot_key(self, on_music_tab: bool = False) -> str:
        """Map the exact active state/preset 1-to-1 to its dedicated Penosa avatar."""
        if self.profile.muted:
            return "mute"
        if on_music_tab or (self.output_engine.is_running and not self.engine.is_running):
            return "edm"
        if self.profile.bypass or self.profile.preset_name == "Cru (Bypass)":
            return "bypass"

        fx_mode = self.profile.voice_fx.mode
        if fx_mode == "anime":
            return "anime"
        if fx_mode == "demon":
            return "demon"
        if fx_mode == "space":
            return "space"
        if fx_mode == "cave":
            return "cave"
        if fx_mode == "megaphone":
            return "megaphone"
        if fx_mode in ("radio", "telephone"):
            return "radio"
        if fx_mode == "cyborg":
            return "cyborg"
        if fx_mode == "robot":
            return "robot"
        if self.profile.preset_name == "Resgate Mic Precário":
            return "studio"
        if fx_mode == "studio" or self.profile.preset_name == "Podcast / Broadcast":
            return "podcast"
        if self.profile.preset_name == "Ultra-Leve (Eco)" or self.profile.denoiser.backend == "rnnoise":
            return "eco"
        return "studio"

    def _resolve_mascot_state(self) -> tuple[str, float, bool, str]:
        """Compute active dedicated Penosa avatar, reactive RMS energy, running state, and playful bubble."""
        on_music_tab = (not self.tabs.isHidden()) and self.tabs.currentIndex() == 3
        avatar_key = self._current_mascot_key(on_music_tab=on_music_tab)

        if self.profile.muted:
            return "mute", -96.0, self.engine.is_running, t("m_muted")

        if avatar_key == "edm":
            om = self.output_engine.metrics
            running = self.output_engine.is_running
            if running:
                txt = t("m_edm_drop") if om.output_rms_db > -34.0 else t("m_edm_wait")
            else:
                txt = t("m_edm_ready", preset=output_preset_display_name(self.output_profile.preset_name))
            return "edm", om.output_rms_db, running, txt

        if self._transient_mascot_ticks > 0:
            self._transient_mascot_ticks -= 1
            rms_now = self.engine.metrics.output_rms_db if self.engine.is_running else -96.0
            return avatar_key, rms_now, self.engine.is_running, self._transient_mascot_msg

        if self.engine.is_recording_test:
            sec = self.engine.test_recording_progress * 5.0
            return avatar_key, self.engine.metrics.output_rms_db, True, t("m_rec", sec=sec)

        if not self.engine.is_running:
            standby_keys = {
                "radio": "m_standby_radio",
                "robot": "m_standby_robot",
                "cyborg": "m_standby_cyborg",
                "megaphone": "m_standby_mega",
                "anime": "m_standby_anime",
                "demon": "m_standby_demon",
                "space": "m_standby_space",
                "cave": "m_standby_cave",
                "podcast": "m_standby_podcast",
                "eco": "m_standby_eco",
                "bypass": "m_standby_bypass",
            }
            return avatar_key, -96.0, False, t(standby_keys.get(avatar_key, "m_standby_default"))

        m = self.engine.metrics
        if self.engine.is_calibrating:
            return "studio", m.input_rms_db, True, t("m_calibrating")
        if self.engine.is_calibrating_voice:
            return "studio", m.input_rms_db, True, t("m_voice_cal")

        if avatar_key == "bypass":
            return "bypass", m.input_rms_db, True, t("m_bypass_active")

        active_fx_msgs = {
            "radio": t("m_radio_talk") if m.output_rms_db > -40.0 else t("m_radio_idle"),
            "megaphone": t("m_mega_talk") if m.output_rms_db > -40.0 else t("m_mega_idle"),
            "robot": t("m_robot"),
            "cyborg": t("m_cyborg", pitch=self.profile.voice_fx.pitch_semitones),
            "anime": t("m_anime_talk") if m.output_rms_db > -40.0 else t("m_anime_idle"),
            "demon": t("m_demon_talk") if m.output_rms_db > -40.0 else t("m_demon_idle"),
            "space": t("m_space_talk") if m.output_rms_db > -40.0 else t("m_space_idle"),
            "cave": t("m_cave_talk") if m.output_rms_db > -40.0 else t("m_cave_idle"),
            "podcast": t("m_podcast_talk") if m.output_rms_db > -38.0 else t("m_podcast_idle"),
            "eco": t("m_eco_talk") if m.output_rms_db > -38.0 else t("m_eco_idle"),
        }
        if avatar_key in active_fx_msgs:
            return avatar_key, m.output_rms_db, True, active_fx_msgs[avatar_key]

        if self.profile.denoiser.aec_enabled and m.aec_far_active and m.aec_erle_db >= 2.0:
            return "studio", m.output_rms_db, True, t("m_aec_block", db=m.aec_erle_db)
        if self.profile.env_shield.enabled and m.env_intruder and m.env_suppression_db >= 3.0:
            if m.env_reason == "voice":
                return "studio", m.output_rms_db, True, t("m_env_voice", db=m.env_suppression_db)
            if m.env_reason == "impact":
                return "studio", m.output_rms_db, True, t("m_env_impact")
            return "studio", m.output_rms_db, True, t("m_env_traffic")
        if (
            self.profile.voice_chain.distance_comp_enabled
            and m.distance_score >= 0.48
            and m.output_rms_db > -38.0
        ):
            return "studio", m.output_rms_db, True, t("m_chair", db=m.distance_gain_db)
        if m.output_rms_db > -38.0:
            return "studio", m.output_rms_db, True, t("m_studio_talk")
        return "studio", m.output_rms_db, True, t("m_studio_idle")

    def _on_advanced_drawer_toggled(self, expanded: bool) -> None:
        self.tabs.setVisible(expanded)
        if expanded:
            self.btn_advanced_drawer.setText(t("drawer_open"))
            if self.height() < 900:
                self.resize(self.width(), 920)
        else:
            self.btn_advanced_drawer.setText(t("drawer_closed"))
            self.resize(self.width(), 725)

    def _update_telemetry(self) -> None:
        if self.engine.is_calibrating:
            self.cal_progress.setValue(int(self.engine.calibration_progress * 100))
        elif self.engine.is_calibrating_voice:
            self.cal_progress.setValue(int(self.engine.voice_calibration_progress * 100))

        # Always animate the mascot stage (reactive to voice/music or breathing idle)
        m_mode, m_rms, m_running, m_txt = self._resolve_mascot_state()
        self.mascot_stage.update_live(m_mode, m_rms, m_running, m_txt)
        self.spectrum.set_accent_color(self.mascot_stage.current_accent_hex())

        if not self.engine.is_running:
            self.meter_in.set_levels(-96.0, -96.0)
            self.meter_out.set_levels(-96.0, -96.0)
            self.lbl_lcd_telemetry.setText(
                f"48 kHz  │  LAT: -- ms  │  DSP: -- ms  │  NR: 0.0 dB  │  AEC: {t('state_standby')}  │  DIST: {t('dist_near')}  │  {t('state_standby')}"
            )
            return

        m = self.engine.metrics
        self.meter_in.set_levels(m.input_rms_db, m.input_peak_db)
        self.meter_out.set_levels(m.output_rms_db, m.output_peak_db)
        notches = (
            self.profile.calibration.notch_freqs_hz
            if (self.profile.calibration.calibrated and self.profile.denoiser.use_calibration_notches)
            else []
        )
        self.spectrum.update_spectra(m.input_spectrum, m.output_spectrum, notch_freqs=notches)

        lat = self.engine.estimated_latency_ms()
        if self.profile.denoiser.aec_enabled:
            aec_txt = f"-{m.aec_erle_db:.0f}dB" if m.aec_far_active else "ON"
        else:
            aec_txt = "OFF"

        if self.profile.voice_chain.distance_comp_enabled and not self.profile.bypass:
            dmap = {"Perto": t("dist_near"), "Médio": t("dist_mid"), "Longe": t("dist_far")}
            dist_txt = f"{dmap.get(m.distance_label, m.distance_label.upper())} ({m.distance_gain_db:+.1f}dB)"
        else:
            dist_txt = "OFF"

        if self.profile.muted:
            state_txt = t("state_muted")
        elif self.profile.bypass:
            state_txt = t("state_bypass")
        elif m.vad_prob is not None:
            state_txt = f"VAD {m.vad_prob:.0%}"
        else:
            state_txt = t("state_voice") if m.gate_open else t("state_silence")

        st_txt = (
            f"ST +{m.tone_correction_db:.1f}dB"
            if (self.profile.studio_enhancer.enabled and not self.profile.bypass)
            else "ST OFF"
        )
        if self.profile.env_shield.enabled and not self.profile.bypass:
            env_txt = f"ENV -{m.env_suppression_db:.0f}dB" if m.env_suppression_db >= 2.0 else "ENV OK"
        else:
            env_txt = "ENV OFF"

        self.lbl_lcd_telemetry.setText(
            f"48 kHz  │  LAT ~{lat:.0f}ms  │  DSP {m.process_ms:.2f}ms ({m.cpu_load_pct:.0f}%)  │  "
            f"NR -{m.noise_reduction_db:.1f}dB  │  {env_txt}  │  {st_txt}  │  AEC {aec_txt}  │  DIST {dist_txt}  │  {state_txt}"
        )
