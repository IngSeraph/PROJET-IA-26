import subprocess
import os
import tempfile
import nbformat

def run_notebook_in_docker(notebook_path, timeout=120):
    """
    Reexecute le notebook dans un conteneur Docker isole.
    Retourne (notebook_reexecute, erreur)
    """
    input_abs  = os.path.abspath(notebook_path)
    output_tmp = os.path.join(
        tempfile.gettempdir(), "nb_output.ipynb"
    )

    cmd = [
        "docker", "run", "--rm",
        "--network", "none",
        "--memory",  "512m",
        "--cpus",    "1.0",
        "-v", f"{input_abs}:/workspace/input.ipynb",
        "-v", f"{output_tmp}:/workspace/output.ipynb",
        "notebookchecker:latest",
        "papermill",
        "/workspace/input.ipynb",
        "/workspace/output.ipynb",
        "--execution-timeout", str(timeout),
        "--no-progress-bar"
    ]

    try:
        result = subprocess.run(
            cmd, capture_output=True,
            text=True, timeout=timeout + 30
        )
        if os.path.exists(output_tmp):
            with open(output_tmp, "r", encoding="utf-8") as f:
                return nbformat.read(f, as_version=4), None
        return None, result.stderr

    except subprocess.TimeoutExpired:
        return None, "Timeout depasse"
    except Exception as e:
        return None, str(e)