"""Cross-platform virtual audio routing diagnostics and Discord/OBS/Meet integration helpers."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field

from penoisa.audio.devices import (
    PORTAUDIO_AVAILABLE,
    PORTAUDIO_ERROR,
    AudioDeviceInfo,
    list_input_devices,
    list_output_devices,
)
from penoisa.audio.linux_virtual import get_linux_virtual_status
from penoisa.platform_info import PlatformInfo, detect_platform

try:
    import winreg
except Exception:
    winreg = None


DEVICE_STATE_ACTIVE = 0x00000001
DEVICE_STATE_DISABLED = 0x00000002
DEVICE_STATE_USER_DISABLED_FLAG = 0x10000000


@dataclass
class IntegrationIssue:
    severity: str  # "error" | "warning" | "info"
    code: str
    title: str
    detail: str
    action_label: str = ""
    action_id: str = ""  # "open_recording" | "open_playback" | "setup_linux_virtual" | "discord_guide"


@dataclass
class IntegrationReport:
    platform_info: PlatformInfo = field(default_factory=detect_platform)
    vb_cable_render_active: bool = False
    vb_cable_capture_active: bool = False
    vb_cable_capture_disabled_in_windows: bool = False
    linux_mic_virtual_ready: bool = False
    linux_music_virtual_ready: bool = False
    available_virtual_pairs: int = 0
    issues: list[IntegrationIssue] = field(default_factory=list)

    @property
    def mic_routing_ready(self) -> bool:
        if self.platform_info.os_name == "windows":
            return self.vb_cable_render_active and self.vb_cable_capture_active
        if self.platform_info.os_name == "linux":
            return self.linux_mic_virtual_ready
        return False


def _check_registry_capture_disabled(name_substring: str = "cable output") -> bool:
    """Check Windows MMDevices registry to detect if a virtual capture device exists but is disabled."""
    if winreg is None:
        return False
    base_path = r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Capture"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base_path) as root:
            idx = 0
            while True:
                try:
                    subkey_name = winreg.EnumKey(root, idx)
                    idx += 1
                except OSError:
                    break
                try:
                    with winreg.OpenKey(root, subkey_name) as dev_key:
                        state, _ = winreg.QueryValueEx(dev_key, "DeviceState")
                    with winreg.OpenKey(root, f"{subkey_name}\\Properties") as prop_key:
                        friendly, _ = winreg.QueryValueEx(
                            prop_key, "{a45c254e-df1c-4efd-8020-67d146a850e0},2"
                        )
                    if name_substring in str(friendly).lower():
                        is_disabled = bool(
                            (state & DEVICE_STATE_DISABLED)
                            or (state & DEVICE_STATE_USER_DISABLED_FLAG)
                        )
                        if is_disabled:
                            return True
                except OSError:
                    continue
    except OSError:
        return False
    return False


def _diagnose_linux(report: IntegrationReport) -> IntegrationReport:
    if not PORTAUDIO_AVAILABLE:
        report.issues.append(
            IntegrationIssue(
                severity="error",
                code="missing_portaudio",
                title="libportaudio2 não encontrado no Linux/WSL",
                detail=(
                    f"PortAudio não pôde ser carregado ({PORTAUDIO_ERROR}). "
                    "Execute: sudo apt install libportaudio2 pulseaudio-utils libasound2-plugins "
                    "ou rode ./scripts/setup_linux.sh"
                ),
                action_label="Ver Guia Linux / WSL",
                action_id="discord_guide",
            )
        )

    vstat = get_linux_virtual_status()
    report.linux_mic_virtual_ready = vstat.mic_ready
    report.linux_music_virtual_ready = vstat.music_sink_exists
    report.available_virtual_pairs = (1 if vstat.mic_ready else 0) + (1 if vstat.music_sink_exists else 0)

    if not vstat.pactl_available:
        report.issues.append(
            IntegrationIssue(
                severity="warning",
                code="missing_pactl",
                title="pactl (pulseaudio-utils) não instalado",
                detail=(
                    "Instale 'pulseaudio-utils' (sudo apt install pulseaudio-utils) para que o PENOISA "
                    "crie automaticamente o microfone virtual 'PENOISA_Virtual_Mic' e a saída de música no PipeWire/PulseAudio."
                ),
                action_label="Ver Guia Linux / WSL",
                action_id="discord_guide",
            )
        )
    elif vstat.error:
        report.issues.append(
            IntegrationIssue(
                severity="warning",
                code="pulse_server_error",
                title="Servidor PipeWire/PulseAudio não respondeu",
                detail=f"Detalhe: {vstat.error}",
                action_label="Ver Guia Linux / WSL",
                action_id="discord_guide",
            )
        )
    elif not vstat.mic_ready:
        report.issues.append(
            IntegrationIssue(
                severity="warning",
                code="linux_virtual_not_created",
                title="Dispositivos virtuais do PENOISA ainda não foram criados no PipeWire/PulseAudio",
                detail=(
                    "Clique no botão ao lado para criar 'PENOISA_Virtual_Mic' (para Discord/OBS/Meet) e "
                    "'PENOISA_Music_Enhancer' (para Música Eletrônica) instantaneamente via pactl."
                ),
                action_label="⚡ Criar Dispositivos Virtuais",
                action_id="setup_linux_virtual",
            )
        )

    if report.platform_info.is_wsl:
        report.issues.append(
            IntegrationIssue(
                severity="info",
                code="wslg_bridge_info",
                title="Rodando dentro do WSL2 / WSLg",
                detail=(
                    "O WSLg faz ponte de áudio via PulseAudio (RDPSource/RDPSink) com os dispositivos padrão do Windows. "
                    "Apps Linux dentro do WSLg usam 'PENOISA_Virtual_Mic' diretamente; já para rotear ao Discord rodando "
                    "no Windows com latência mínima WASAPI, execute o PENOISA no Windows nativo."
                ),
            )
        )

    return report


def diagnose_integration(
    input_devices: list[AudioDeviceInfo] | None = None,
    output_devices: list[AudioDeviceInfo] | None = None,
) -> IntegrationReport:
    """Inspect OS audio routing (Windows WASAPI+VB-Cable or Linux PipeWire/PulseAudio/WSL2)."""
    pinfo = detect_platform()
    report = IntegrationReport(platform_info=pinfo)

    if pinfo.os_name == "linux":
        return _diagnose_linux(report)

    inputs = input_devices if input_devices is not None else list_input_devices(wasapi_only=True)
    outputs = output_devices if output_devices is not None else list_output_devices(wasapi_only=True)

    vb_render = [d for d in outputs if "cable input" in d.name.lower() or "vb-audio" in d.name.lower()]
    vb_capture = [d for d in inputs if "cable output" in d.name.lower() or "vb-audio" in d.name.lower()]

    report.vb_cable_render_active = len(vb_render) > 0
    report.vb_cable_capture_active = len(vb_capture) > 0
    report.available_virtual_pairs = min(len(vb_render), len(vb_capture))

    if not report.vb_cable_capture_active:
        report.vb_cable_capture_disabled_in_windows = _check_registry_capture_disabled("cable output")

    if not report.vb_cable_render_active and not report.vb_cable_capture_active:
        report.issues.append(
            IntegrationIssue(
                severity="error",
                code="no_virtual_cable",
                title="VB-Audio Virtual Cable não encontrado",
                detail=(
                    "Instale o VB-Audio Virtual Cable gratuito para que Discord, Meet e OBS "
                    "enxerguem o PENOISA como microfone virtual."
                ),
                action_label="Ver Guia de Integração",
                action_id="discord_guide",
            )
        )
    elif report.vb_cable_render_active and not report.vb_cable_capture_active:
        if report.vb_cable_capture_disabled_in_windows:
            report.issues.append(
                IntegrationIssue(
                    severity="error",
                    code="cable_output_disabled",
                    title="CABLE Output está DESABILITADO no Windows (Discord não vai enxergá-lo)",
                    detail=(
                        "O lado de gravação 'CABLE Output (VB-Audio Virtual Cable)' está desabilitado no "
                        "Painel de Som do Windows. Clique no botão ao lado → botão direito na lista → "
                        "'Mostrar Dispositivos Desabilitados' → clique direito em CABLE Output → Habilitar."
                    ),
                    action_label="Abrir Aba Gravação (mmsys.cpl)",
                    action_id="open_recording",
                )
            )
        else:
            report.issues.append(
                IntegrationIssue(
                    severity="warning",
                    code="cable_output_missing",
                    title="CABLE Output não apareceu como microfone WASAPI",
                    detail=(
                        "Verifique na aba Gravação do Windows se 'CABLE Output (VB-Audio Virtual Cable)' "
                        "está habilitado e configurado para 48000 Hz."
                    ),
                    action_label="Abrir Aba Gravação (mmsys.cpl)",
                    action_id="open_recording",
                )
            )

    for d in vb_render + vb_capture:
        if d.default_samplerate != 48000:
            report.issues.append(
                IntegrationIssue(
                    severity="warning",
                    code="sample_rate_mismatch",
                    title=f"Taxa de amostragem diferente de 48 kHz em {d.name}",
                    detail=(
                        f"Encontrado {d.default_samplerate} Hz. Ajuste para '2 canais, 16/24 bits, 48000 Hz' "
                        "em Propriedades → Avançado no Painel de Som do Windows para latência mínima sem estalos."
                    ),
                    action_label="Abrir Painel de Som",
                    action_id="open_recording" if d.is_input else "open_playback",
                )
            )

    if report.available_virtual_pairs < 2 and report.mic_routing_ready:
        report.issues.append(
            IntegrationIssue(
                severity="info",
                code="single_virtual_cable",
                title="1 cabo virtual ativo (Mic OU Saída por vez — ou instale 2º cabo para ambos)",
                detail=(
                    "Você pode rodar o Pipeline de Entrada (Mic → Discord) ou o Pipeline de Saída "
                    "(Música → Fone) usando este cabo virtual. Para rodar os dois ao mesmo tempo sem loop, "
                    "instale um segundo cabo virtual (ex.: VB-Cable A+B ou Hi-Fi Cable)."
                ),
            )
        )

    return report


# Backwards-compatible alias
diagnose_windows_integration = diagnose_integration


def open_system_sound_panel(tab: str = "recording") -> bool:
    """Open native OS sound mixer (Windows mmsys.cpl or Linux pavucontrol/desktop settings)."""
    pinfo = detect_platform()
    if pinfo.os_name == "windows":
        tab_idx = "1" if tab == "recording" else "0"
        subprocess.Popen(["control.exe", f"mmsys.cpl,,{tab_idx}"], shell=False)
        return True
    if pinfo.os_name == "linux":
        for cmd in (
            ["pavucontrol", "-t", "4" if tab == "recording" else "3"],
            ["gnome-control-center", "sound"],
            ["kcmshell6", "kcm_pulseaudio"],
        ):
            if shutil.which(cmd[0]) is not None:
                subprocess.Popen(cmd, shell=False)
                return True
    return False


open_windows_sound_panel = open_system_sound_panel


WINDOWS_DISCORD_GUIDE = """\
<h3>Como integrar o PENOISA no Windows (Discord, Meet, Zoom e OBS)</h3>

<b>1. Verifique o Cabo Virtual no Windows (1 única vez)</b><br>
• Abra a aba <b>Gravação</b> do Painel de Som (<code>mmsys.cpl</code>).<br>
• Garanta que <b>CABLE Output (VB-Audio Virtual Cable)</b> esteja <b>Habilitado</b> e em <b>48000 Hz</b>.<br>
• Na aba <b>Reprodução</b>, deixe seu fone/caixa físico (<b>Alto-falantes Realtek</b>) como Dispositivo Padrão.<br><br>

<b>2. Configuração recomendada no Discord (Voz e Vídeo)</b><br>
• <b>Dispositivo de Entrada:</b> <code>CABLE Output (VB-Audio Virtual Cable)</code><br>
• <b>Dispositivo de Saída:</b> <code>Alto-falantes (2- Realtek(R) Audio)</code><br>
• <b>Supressão de Ruído (Krisp / Padrão):</b> <b>DESLIGAR (Nenhum)</b> — preserva DeepFilterNet 3 e efeitos de Rádio/Robô + Roger Beep.<br>
• <b>Cancelamento de Eco e Controle Automático de Ganho (AGC):</b> <b>DESLIGAR</b>.<br>
• <b>Sensibilidade de Entrada:</b> manual em ~<b>-65 dB</b>.<br><br>

<b>3. Entrada + Saída (Música Eletrônica) ao mesmo tempo</b><br>
• Instale um 2º cabo virtual (ex.: VB-Cable A+B ou Hi-Fi Cable) para deixar o 1º cabo no Microfone → Discord e o 2º cabo na Saída de Música → Fone.
"""

LINUX_DISCORD_GUIDE = """\
<h3>Como integrar o PENOISA no Linux (PipeWire / PulseAudio) e WSL2</h3>

<b>1. Dispositivos virtuais automáticos (zero drivers externos!)</b><br>
• No Linux (PipeWire com <code>pipewire-pulse</code> ou PulseAudio), o PENOISA cria automaticamente via <code>pactl</code>:<br>
&nbsp;&nbsp;– <b><code>PENOISA_Virtual_Mic</code></b>: aparece como microfone padrão no Discord, OBS, Chrome/Meet e Zoom.<br>
&nbsp;&nbsp;– <b><code>PENOISA_Music_Enhancer</code></b>: aparece como caixa de som virtual para Spotify, navegador e jogos.<br>
• Você pode criá-los clicando em <b>⚡ Criar Dispositivos Virtuais</b> ou rodando:<br>
&nbsp;&nbsp;<code>uv run penoisa --setup-linux-virtual</code> (e remover com <code>--teardown-linux-virtual</code>).<br><br>

<b>2. Roteamento no <code>pavucontrol</code> / PipeWire (qpwgraph / Helvum)</b><br>
• Inicie a engine do PENOISA e no <code>pavucontrol</code> (ou <code>qpwgraph</code>):<br>
&nbsp;&nbsp;– Aba <b>Gravação</b>: direcione o stream de entrada do PENOISA para o seu microfone físico (ex.: Fifine USB).<br>
&nbsp;&nbsp;– Aba <b>Reprodução</b>: direcione o stream de saída do PENOISA para <code>PENOISA_Mic_Bus</code>.<br>
• No <b>Discord / OBS / Meet</b>: selecione <b><code>PENOISA_Virtual_Mic</code></b> como microfone e <b>desative Krisp / AEC / AGC</b>.<br><br>

<b>3. Nota específica para WSL2 (WSLg)</b><br>
• Dentro do WSL2, o WSLg fornece <code>PULSE_SERVER=unix:/mnt/wslg/PulseServer</code> conectado ao microfone e fone padrão do Windows.<br>
• Para instalar dependências de sistema no Debian/Ubuntu/WSL2, execute:<br>
&nbsp;&nbsp;<code>./scripts/setup_linux.sh</code><br>
• Apps Linux rodando no WSLg usam o PENOISA diretamente; para Discord rodando no Windows, execute o PENOISA no Windows nativo para latência mínima WASAPI.
"""

DISCORD_INTEGRATION_GUIDE = WINDOWS_DISCORD_GUIDE


def get_integration_guide_html() -> str:
    pinfo = detect_platform()
    return LINUX_DISCORD_GUIDE if pinfo.os_name == "linux" else WINDOWS_DISCORD_GUIDE
