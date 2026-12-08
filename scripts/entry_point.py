"""Frozen executable entry point for PyInstaller builds of PENOISA."""

from penoisa.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
