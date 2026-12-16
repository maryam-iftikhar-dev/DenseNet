"""Convert the '# %%'-style script into a Jupyter/Kaggle notebook."""
import json, sys

src_path, out_path = sys.argv[1], sys.argv[2]
text = open(src_path, encoding="utf-8").read()
cells, cur, kind = [], [], None

def flush():
    global cur, kind
    if kind is None:
        return
    lines = cur
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    if kind == "markdown":
        lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines]
        cells.append({"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines]})
    elif lines:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": [l + "\n" for l in lines]})
    cur = []

for line in text.splitlines():
    if line.startswith("# %% [markdown]"):
        flush(); kind = "markdown"; continue
    if line.startswith("# %%"):
        flush(); kind = "code"; continue
    cur.append(line)
flush()
for i, c in enumerate(cells):
    c["id"] = f"cell-{i:02d}"
    if c["source"]:
        c["source"][-1] = c["source"][-1].rstrip("\n")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"},
                   "kaggle": {"accelerator": "gpu", "isGpuEnabled": True, "isInternetEnabled": False}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(out_path, "w", encoding="utf-8"), indent=1)
print(f"{len(cells)} cells -> {out_path}")
