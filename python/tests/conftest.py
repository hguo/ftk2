import sys
import pathlib

# Ensure `python/` is on sys.path so `import ftk2` resolves to python/ftk2/
# (pure-Python package, no install required for tutorials).
repo = pathlib.Path(__file__).resolve().parents[2]
py_pkg = repo / "python"
if str(py_pkg) not in sys.path:
    sys.path.insert(0, str(py_pkg))

# Also add repo root for tools/ imports if needed
if str(repo) not in sys.path:
    sys.path.insert(0, str(repo))
