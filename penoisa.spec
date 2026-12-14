# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for PENOISA Windows builds (supports both onedir and --onefile via PENOISA_ONEFILE=1)."""

import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH)
ONEFILE = os.environ.get("PENOISA_ONEFILE", "0") == "1"

datas = [
    (str(ROOT / "penoisa" / "assets"), "penoisa/assets"),
]
binaries = []
hiddenimports = [
    "penoisa",
    "penoisa.__main__",
    "penoisa.i18n",
    "penoisa.paths",
    "penoisa.platform_info",
    "penoisa.system_integration",
    "penoisa.updater",
    "penoisa.audio.loopback",
    "penoisa.audio.linux_virtual",
    "penoisa.dsp.aec",
    "penoisa.dsp.autoeq",
    "penoisa.dsp.distance",
    "penoisa.dsp.env_shield",
    "penoisa.dsp.output_pipeline",
    "penoisa.dsp.studio_enhancer",
    "penoisa.ui.hotkeys",
    "penoisa.ui.mascot_widget",
    "sounddevice",
    "_sounddevice_data",
    "pyaudiowpatch",
    "onnxruntime",
    "scipy.signal",
    "scipy.ndimage",
]

for pkg in ("deepfilter_stream", "pyrnnoise", "soxr"):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception:
        pass

try:
    datas += collect_data_files("_sounddevice_data")
except Exception:
    pass

try:
    binaries += collect_dynamic_libs("onnxruntime")
except Exception:
    pass

# Exclude heavy unused frameworks (cuts bundle size by >350 MB!)
excludes = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQml",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtSql",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtTest",
    "matplotlib",
    "av",
    "pedalboard",
    "PIL.ImageTk",
    "tkinter",
    "pytest",
    "IPython",
]

a = Analysis(
    [str(ROOT / "scripts" / "entry_point.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=1,
)

# Prune unneeded PySide6 / Qt6 WebEngine / QML / PDF DLLs if pulled transitively
DROP_PREFIXES = (
    "qt6webengine",
    "qt6pdf",
    "qt6qml",
    "qt6quick",
    "qt63d",
    "qt6multimedia",
    "qt6designer",
    "qt6charts",
    "qt6sql",
    "opengl32sw",
)
a.binaries = [
    entry for entry in a.binaries
    if not os.path.basename(entry[0]).lower().startswith(DROP_PREFIXES)
]
a.datas = [
    entry for entry in a.datas
    if "qtwebengine" not in entry[0].lower() and "translations" not in entry[0].lower()
]

pyz = PYZ(a.pure)

icon_file = str(ROOT / "penoisa" / "assets" / "app_icon.ico")

if ONEFILE:
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.datas,
        [],
        name="PENOISA-Portable",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=False,
        icon=icon_file,
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="PENOISA",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=False,
        icon=icon_file,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        name="PENOISA",
    )
