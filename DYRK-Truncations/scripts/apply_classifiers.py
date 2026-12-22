"""Runs shared/apply_classifiers.py with this folder's config.py.

The code was identical in DYRK-Truncations and HeLa-Stress-Granules;
it reads everything plate-specific from `import config`, so one copy serves both.
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                       # this plate's config.py
runpy.run_path(str(HERE.parents[1] / "shared" / "apply_classifiers.py"), run_name="__main__")
