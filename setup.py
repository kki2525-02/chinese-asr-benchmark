"""Legacy setup.py — kept for `pip install -e .` compatibility on older toolchains.

All canonical project metadata lives in ``pyproject.toml``. This shim allows
editable installs in environments that have not yet upgraded to PEP 660.
"""
from setuptools import setup

if __name__ == "__main__":
    setup()
