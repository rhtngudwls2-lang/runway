"""Build notebook/runway_petfinder.ipynb from notebook/runway_notebook.py (percent format)
and embed docs/writeup_template.md into the Writeup cell."""
import os
import re
import sys

import nbformat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(ROOT, "notebook", "runway_notebook.py"), encoding="utf-8").read()
template = open(os.path.join(ROOT, "docs", "writeup_template.md"), encoding="utf-8").read()
assert '"""' not in template
src = src.replace("__WRITEUP_TEMPLATE__", template)

nb = nbformat.v4.new_notebook()
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
for chunk in re.split(r"^# %%", src, flags=re.M)[1:]:
    header, _, body = chunk.partition("\n")
    if "[markdown]" in header:
        lines = [re.sub(r"^# ?", "", ln) for ln in body.strip("\n").splitlines()]
        nb.cells.append(nbformat.v4.new_markdown_cell("\n".join(lines)))
    else:
        nb.cells.append(nbformat.v4.new_code_cell(body.strip("\n")))
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "notebook", "runway_petfinder.ipynb")
nbformat.write(nb, out)
print(f"{len(nb.cells)} cells -> {out}")
