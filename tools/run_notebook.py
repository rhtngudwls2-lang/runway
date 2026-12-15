"""Execute the notebook headlessly. Usage: python tools/run_notebook.py [output.ipynb]
Set RUNWAY_DATA_ROOT and RUNWAY_OUT to run outside Kaggle."""
import os
import sys
import time

import nbformat
from nbclient import NotebookClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
nb = nbformat.read(os.path.join(ROOT, "notebook", "runway_petfinder.ipynb"), as_version=4)
t0 = time.time()
NotebookClient(nb, timeout=3600, kernel_name="python3").execute()
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("RUNWAY_OUT", "."), "executed.ipynb")
nbformat.write(nb, out)
print(f"executed in {time.time() - t0:.0f}s -> {out}")
