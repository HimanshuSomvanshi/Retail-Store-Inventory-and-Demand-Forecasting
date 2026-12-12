"""Run the full project pipeline: execute the notebooks in order.

    python run_pipeline.py            # run 01 -> 02 -> 03
    python run_pipeline.py --skip-eda # run 02 -> 03 only

Each notebook is executed in place (outputs are saved into the .ipynb),
so results can be reviewed afterwards in Jupyter / VS Code.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ["01_eda.ipynb", "02_preprocessing.ipynb", "03_modelling.ipynb"]


def run_notebook(path: Path, timeout: int = 1800) -> None:
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}})
    client.execute()
    nbformat.write(nb, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-eda", action="store_true", help="skip 01_eda.ipynb")
    args = parser.parse_args()

    notebooks = NOTEBOOKS[1:] if args.skip_eda else NOTEBOOKS
    for name in notebooks:
        start = time.time()
        print(f"Running {name} ...", flush=True)
        try:
            run_notebook(ROOT / "notebooks" / name)
        except Exception as exc:  # report which notebook failed and stop
            print(f"FAILED: {name}\n{exc}", file=sys.stderr)
            return 1
        print(f"  done in {time.time() - start:.0f}s")
    print("Pipeline finished. Results in data/processed/, models/ and reports/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
