#!/usr/bin/env python3
"""Compatibility entrypoint; forwards to the independent local runner."""
import os
from pathlib import Path
import sys
entry=Path(__file__).with_name('run_cross_cancer.py')
os.execv(sys.executable,[sys.executable,str(entry),*(sys.argv[1:] or ['status'])])
