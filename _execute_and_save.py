import json
import io
import sys
import contextlib
import traceback

with open("embed_offload_colab.ipynb") as f:
    nb = json.load(f)

namespace = {"__name__": "__main__"}

def should_execute(src: str) -> tuple[bool, str]:
    s = src.lstrip()
    if s.startswith("!"):
        return False, "skipped: shell command"
    if s.startswith("%%writefile"):
        return False, "skipped: writefile (embed_offload.py already exists)"
    if 'Phi-3-mini-4k-instruct' in src:
        return False, "skipped: too heavy for local MPS"
    if "pythia-1b" in src:
        return False, "skipped: too heavy for local MPS"
    return True, ""


def capture_exec(src, ns):
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    error = None
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        try:
            exec(compile(src, "<cell>", "exec"), ns)
        except Exception as e:
            error = traceback.format_exc()
    return out_buf.getvalue(), err_buf.getvalue(), error


def text_output(text):
    return {
        "output_type": "stream",
        "name": "stdout",
        "text": text.splitlines(keepends=True),
    }


def error_output(err_text):
    return {
        "output_type": "error",
        "ename": "Exception",
        "evalue": "See traceback",
        "traceback": err_text.splitlines(keepends=True),
    }


exec_count = 0
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    do, reason = should_execute(src)
    print(f"[cell {i}] {'EXEC' if do else 'SKIP'}  ({reason})" if reason else f"[cell {i}] EXEC")
    if not do:
        cell["outputs"] = [text_output(f"# (not executed locally on MPS — {reason})\n")]
        cell["execution_count"] = None
        continue
    exec_count += 1
    out, err, error = capture_exec(src, namespace)
    cell["execution_count"] = exec_count
    outputs = []
    if out:
        outputs.append(text_output(out))
    if err:
        outputs.append(text_output(err))
    if error:
        outputs.append(text_output("\n" + error))
    cell["outputs"] = outputs

with open("embed_offload_colab_executed.ipynb", "w") as f:
    json.dump(nb, f, indent=2)

print(f"\nSaved executed notebook to: embed_offload_colab_executed.ipynb")
print(f"Executed {exec_count} cells")
