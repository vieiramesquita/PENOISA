"""CLI & GUI entrypoint for PENOISA."""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np


def _cmd_list_devices() -> int:
    from penoisa.audio.devices import (
        list_input_devices,
        list_output_devices,
        pick_default_input,
        pick_default_virtual_output,
    )

    inputs = list_input_devices(wasapi_only=True)
    outputs = list_output_devices(wasapi_only=True)
    def_in = pick_default_input(inputs)
    def_out = pick_default_virtual_output(outputs)

    print("=== PENOISA — Microfones (WASAPI) ===")
    for d in inputs:
        mark = " *AUTO*" if def_in and d.index == def_in.index else ""
        print(f"  [{d.index:2d}] {d.name} ({d.max_input_channels}ch @ {d.default_samplerate} Hz){mark}")

    print("\n=== PENOISA — Saídas (WASAPI) ===")
    for d in outputs:
        mark = " *AUTO-VIRTUAL*" if def_out and d.index == def_out.index else ""
        print(f"  [{d.index:2d}] {d.name} ({d.max_output_channels}ch @ {d.default_samplerate} Hz){mark}")
    return 0


def _cmd_benchmark() -> int:
    from penoisa.config import apply_preset, default_profile_for_device
    from penoisa.dsp.pipeline import InputPipeline

    sr = 48000
    block = 480  # 10 ms
    rng = np.random.default_rng(7)
    t = np.arange(block, dtype=np.float32) / sr
    voice_like = (0.18 * np.sin(2 * np.pi * 180 * t) + 0.08 * np.sin(2 * np.pi * 540 * t)).astype(np.float32)

    print(f"=== PENOISA DSP Benchmark (48 kHz, bloco = {block} amostras = 10.00 ms) ===")
    for preset in ("Studio Cristalino", "Ultra-Leve (Eco)", "Rádio / Walkie-Talkie", "Robô / Androide", "Ciborgue Grave"):
        prof = apply_preset(default_profile_for_device("Fifine Microphone"), preset)
        pipe = InputPipeline(prof, sample_rate=sr)
        pipe.preload()

        # Warmup
        for _ in range(10):
            pipe.process_block(voice_like + rng.normal(0, 0.015, block).astype(np.float32))

        n_iters = 100
        times = []
        for _ in range(n_iters):
            chunk = voice_like + rng.normal(0, 0.015, block).astype(np.float32)
            t0 = time.perf_counter()
            pipe.process_block(chunk)
            times.append((time.perf_counter() - t0) * 1000.0)

        avg_ms = float(np.mean(times))
        p95_ms = float(np.percentile(times, 95))
        rt_pct = (avg_ms / 10.0) * 100.0
        print(f"  {preset:<24s} | avg = {avg_ms:5.2f} ms | p95 = {p95_ms:5.2f} ms | load = {rt_pct:4.1f}% of 10ms budget")
    return 0


def _cmd_diagnose() -> int:
    from penoisa.audio.integration import diagnose_integration

    rep = diagnose_integration()
    p = rep.platform_info
    print(f"=== PENOISA — Diagnóstico ({p.os_name.upper()} / {p.audio_backend}{' / WSL2' if p.is_wsl else ''}) ===")
    if p.os_name == "windows":
        print(f"  VB-Cable Render  (CABLE Input) : {'ATIVO' if rep.vb_cable_render_active else 'AUSENTE'}")
        print(f"  VB-Cable Capture (CABLE Output): {'ATIVO' if rep.vb_cable_capture_active else ('DESABILITADO NO WINDOWS' if rep.vb_cable_capture_disabled_in_windows else 'AUSENTE')}")
    else:
        print(f"  PENOISA_Virtual_Mic (PipeWire/Pulse)  : {'ATIVO' if rep.linux_mic_virtual_ready else 'NÃO CRIADO'}")
        print(f"  PENOISA_Music_Enhancer (Saída Virtual): {'ATIVO' if rep.linux_music_virtual_ready else 'NÃO CRIADO'}")
    print(f"  Pronto para Discord/OBS/Meet          : {'SIM' if rep.mic_routing_ready else 'NÃO (ação necessária)'}")
    for issue in rep.issues:
        print(f"  [{issue.severity.upper()}] {issue.title}")
        print(f"         {issue.detail}")
    return 0


def _cmd_setup_linux_virtual() -> int:
    from penoisa.audio.linux_virtual import setup_linux_virtual_devices

    res = setup_linux_virtual_devices()
    if res.error:
        print(f"ERRO: {res.error}")
        return 1
    print(f"Servidor: {res.server_name}")
    print(f"  PENOISA_Mic_Bus        : {'OK' if res.mic_sink_exists else 'FALHOU'}")
    print(f"  PENOISA_Virtual_Mic    : {'OK' if res.mic_source_exists else 'FALHOU'}")
    print(f"  PENOISA_Music_Enhancer : {'OK' if res.music_sink_exists else 'FALHOU'}")
    return 0


def _cmd_teardown_linux_virtual() -> int:
    from penoisa.audio.linux_virtual import teardown_linux_virtual_devices

    n = teardown_linux_virtual_devices()
    print(f"Removidos {n} módulo(s) virtuais do PENOISA no PipeWire/PulseAudio.")
    return 0


def _launch_gui(minimized: bool = False) -> int:
    from PySide6.QtWidgets import QApplication
    from penoisa.ui.main_window import PenoisaMainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("PENOISA")
    app.setQuitOnLastWindowClosed(False)
    win = PenoisaMainWindow()
    if minimized:
        win.hide()
    else:
        win.show()
    return app.exec()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PENOISA — Personal Noise Filtering & Audio Improvement")
    parser.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    parser.add_argument("--benchmark", action="store_true", help="Run real-time 10ms block DSP benchmark")
    parser.add_argument("--diagnose", action="store_true", help="Diagnose OS/Discord virtual audio routing")
    parser.add_argument("--minimized", action="store_true", help="Launch minimized in the System Tray")
    parser.add_argument(
        "--setup-linux-virtual",
        action="store_true",
        help="Create PipeWire/PulseAudio virtual mic and music sink (Linux/WSL)",
    )
    parser.add_argument(
        "--teardown-linux-virtual",
        action="store_true",
        help="Unload PENOISA PipeWire/PulseAudio virtual modules (Linux/WSL)",
    )
    args = parser.parse_args(argv)

    if args.list_devices:
        return _cmd_list_devices()
    if args.benchmark:
        return _cmd_benchmark()
    if args.diagnose:
        return _cmd_diagnose()
    if args.setup_linux_virtual:
        return _cmd_setup_linux_virtual()
    if args.teardown_linux_virtual:
        return _cmd_teardown_linux_virtual()
    return _launch_gui(minimized=args.minimized)


if __name__ == "__main__":
    raise SystemExit(main())
