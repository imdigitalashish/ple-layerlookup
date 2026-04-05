import json
import sys
import io
import traceback

with open("embed_offload_colab.ipynb") as f:
    nb = json.load(f)

namespace = {"__name__": "__main__"}
failed = []

SKIP_CELL_PREFIXES = [
    "# Comment this out if your GPU has less than 8 GB VRAM",
    'result_pythia_1b = benchmark_model(\n    "EleutherAI/pythia-1b"',
]

for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])

    if src.lstrip().startswith("!"):
        print(f"[cell {i}] SKIP shell command")
        continue
    if src.lstrip().startswith("%%writefile"):
        print(f"[cell {i}] SKIP %%writefile (already exists locally)")
        continue
    if any(src.lstrip().startswith(p) for p in SKIP_CELL_PREFIXES):
        print(f"[cell {i}] SKIP big model (too heavy for local MPS)")
        continue

    print(f"\n{'='*60}")
    print(f"[cell {i}] RUNNING:")
    first_line = src.split('\n')[0][:70]
    print(f"  {first_line}")
    print('='*60)
    try:
        exec(compile(src, f"<cell {i}>", "exec"), namespace)
    except Exception as e:
        print(f"\n❌ CELL {i} FAILED: {type(e).__name__}: {e}")
        traceback.print_exc(limit=3)
        failed.append((i, first_line, str(e)))
        if i < 10:
            break

print(f"\n\n{'#'*60}")
print(f"RESULT: {len(failed)} failed cells")
if failed:
    for i, line, err in failed:
        print(f"  [{i}] {line}: {err}")
else:
    print("All cells passed!")
print('#'*60)
