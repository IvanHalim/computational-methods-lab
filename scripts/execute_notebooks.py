"""Execute each notebook in a new kernel tied to this Python interpreter.

Examples:
  python scripts/execute_notebooks.py
  python scripts/execute_notebooks.py --pattern '08_*.ipynb'
  python scripts/execute_notebooks.py --in-place
"""

import argparse
import atexit
import json
import os
from pathlib import Path
import platform
import sys
import subprocess
import tempfile
import time
import traceback
from datetime import datetime, timezone
from importlib.metadata import version
import nbformat
from nbclient import NotebookClient
from jupyter_client import AsyncKernelManager

ROOT = Path(__file__).resolve().parents[1]


def execute_in_process(source, destination):
    """Socket-free IPython execution, called in a fresh child process per notebook.

    Captures printed output and rich displays, including inline figures. This
    executes real notebook cells, but does not exercise Jupyter's wire protocol.
    """
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    import matplotlib

    matplotlib.use("module://matplotlib_inline.backend_inline")
    from matplotlib_inline.backend_inline import configure_inline_support

    shell = InteractiveShell.instance()
    configure_inline_support(shell, "module://matplotlib_inline.backend_inline")
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    os.chdir(ROOT)
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        cell.outputs = []
        with capture_output() as captured:
            result = shell.run_cell(cell.source, store_history=True)
        cell.execution_count = result.execution_count
        if captured.stdout:
            cell.outputs.append(
                nbformat.v4.new_output("stream", name="stdout", text=captured.stdout)
            )
        if captured.stderr:
            cell.outputs.append(
                nbformat.v4.new_output("stream", name="stderr", text=captured.stderr)
            )
        for rich in captured.outputs:
            cell.outputs.append(
                nbformat.v4.new_output("display_data", data=rich.data, metadata=rich.metadata)
            )
        error = result.error_before_exec or result.error_in_exec
        if error:
            nbformat.write(notebook, destination)
            raise RuntimeError(
                f"Cell {cell.execution_count} failed: {error}\n{captured.stdout}\n{captured.stderr}"
            ) from error
    nbformat.write(notebook, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="*.ipynb")
    parser.add_argument("--in-place", action="store_true", help="also update original notebooks")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument(
        "--transport",
        choices=["tcp", "ipc"],
        default="tcp",
        help="ipc supports restricted Unix hosts; use tcp on Windows",
    )
    parser.add_argument(
        "--engine",
        choices=["nbclient", "process"],
        default="nbclient",
        help="process executes real cells in isolated IPython processes without sockets; timeout is per notebook",
    )
    args = parser.parse_args()
    notebooks = sorted((ROOT / "notebooks").glob(args.pattern))
    if not notebooks:
        parser.error("no notebooks matched")
    output = ROOT / "artifacts" / "executed"
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "versions": {
            name: version(name) for name in ["numpy", "scipy", "scikit-learn", "nbclient"]
        },
        "engine": args.engine,
        "transport": args.transport if args.engine == "nbclient" else None,
        "isolation": "fresh Jupyter kernel"
        if args.engine == "nbclient"
        else "fresh Python process with IPython",
        "notebooks": [],
    }
    # A private kernelspec prevents accidentally executing a global Python kernel.
    with tempfile.TemporaryDirectory(prefix="cml-kernel-") as tmp:
        kernel = Path(tmp) / "kernels" / "cml-validation"
        kernel.mkdir(parents=True)
        (kernel / "kernel.json").write_text(
            json.dumps(
                {
                    "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                    "display_name": "CML validation",
                    "language": "python",
                    "env": {
                        "MPLBACKEND": "module://matplotlib_inline.backend_inline",
                        "PYTHONHASHSEED": "0",
                        "OMP_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1",
                    },
                }
            ),
            encoding="utf-8",
        )
        old_jupyter_path = os.environ.get("JUPYTER_PATH")
        os.environ["JUPYTER_PATH"] = tmp + (
            os.pathsep + old_jupyter_path if old_jupyter_path else ""
        )
        try:
            for path in notebooks:
                started = time.perf_counter()
                record = {"name": path.name}
                try:
                    notebook = nbformat.read(path, as_version=4)
                    nbformat.validate(notebook)
                    if args.engine == "process":
                        env = {
                            **os.environ,
                            "PYTHONHASHSEED": "0",
                            "OMP_NUM_THREADS": "1",
                            "OPENBLAS_NUM_THREADS": "1",
                        }
                        completed = subprocess.run(
                            [
                                sys.executable,
                                str(Path(__file__).resolve()),
                                "--worker",
                                str(path),
                                str(output / path.name),
                            ],
                            capture_output=True,
                            text=True,
                            timeout=args.timeout,
                            env=env,
                        )
                        if completed.returncode:
                            raise RuntimeError(completed.stdout + completed.stderr)
                        notebook = nbformat.read(output / path.name, as_version=4)
                    else:
                        manager_options = {"transport": args.transport}
                        if args.transport == "ipc":
                            manager_options["ip"] = str(Path(tmp) / "socket")
                        manager = AsyncKernelManager(
                            kernel_name="cml-validation", **manager_options
                        )
                        client = NotebookClient(
                            notebook,
                            km=manager,
                            timeout=args.timeout,
                            resources={"metadata": {"path": str(ROOT)}},
                        )
                        try:
                            client.execute(cleanup_kc=True)
                        finally:
                            # A supplied manager is owned by this runner, not nbclient.
                            from jupyter_core.utils import run_sync

                            if manager.has_kernel:
                                run_sync(manager.shutdown_kernel)(now=True)
                            if client.kc is not None:
                                client.kc.stop_channels()
                            atexit.unregister(client._cleanup_kernel)
                    nbformat.write(notebook, output / path.name)
                    if args.in_place:
                        nbformat.write(notebook, path)
                    record.update(
                        status="passed",
                        code_cells=sum(c.cell_type == "code" for c in notebook.cells),
                        error_outputs=sum(
                            o.output_type == "error"
                            for c in notebook.cells
                            if c.cell_type == "code"
                            for o in c.outputs
                        ),
                    )
                except Exception as error:
                    record.update(status="failed", error=str(error))
                    (output / (path.stem + ".error.txt")).write_text(
                        traceback.format_exc(), encoding="utf-8"
                    )
                record["seconds"] = round(time.perf_counter() - started, 3)
                report["notebooks"].append(record)
                print(
                    f"{record['status'].upper():6} {path.name} ({record['seconds']}s)", flush=True
                )
                (ROOT / "artifacts" / "notebook_execution.json").write_text(
                    json.dumps(report, indent=2) + "\n", encoding="utf-8"
                )
        finally:
            if old_jupyter_path is None:
                os.environ.pop("JUPYTER_PATH", None)
            else:
                os.environ["JUPYTER_PATH"] = old_jupyter_path
    if any(r["status"] != "passed" for r in report["notebooks"]):
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        execute_in_process(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        main()
