#!/usr/bin/env python3
"""
Backward-compatible entry point. Prefer using the `mutateval` CLI command
after installing the package with `pip install -e .`.
"""
from mutateval.cli import main

if __name__ == "__main__":
    main()
