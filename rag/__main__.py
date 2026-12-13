"""Console entry point for the installed `clipcite` command.

A deliberate shim rather than a refactor. Every module here imports its siblings as
top-level names (`from core.config import ...`) through the sys.path insert they already
carry — 26 files do this. Rewriting all of them to package-relative imports would break
running the CLI directly out of the repo (`python3 cli.py ...`), which is how the README,
the offline self-tests and the existing docs all invoke it.

So this puts the package directory on sys.path and hands off to cli.py, preserving both
entry points. The cost is that those subfolder names become importable in this process;
that is acceptable for a CLI, which owns its process, and is documented in pyproject.toml
as the reason there is no stable library API yet.
"""

import runpy
import sys
from pathlib import Path


def main() -> None:
    pkg_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(pkg_dir))
    # run_name="__main__" so cli.py's argparse block executes exactly as it does when the
    # file is run directly.
    runpy.run_path(str(pkg_dir / "cli.py"), run_name="__main__")


if __name__ == "__main__":
    main()
