"""Regenerate the requested IEEE figures from the completed evidence ledgers."""

import argparse
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
FIGURES = {
    1: ("atlas/build.py",),
    2: ("figure_fresnel.py",),
    3: ("shell/render_shell.py", "--main-figure", str(HERE / "figures/figure3_blind_shell"),
        "--all-cuts", str(HERE / "figures/shell_sections")),
    4: ("figure_mechanism.py",),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", nargs="+", type=int, choices=FIGURES, default=tuple(FIGURES))
    for index in parser.parse_args().figures:
        script, *arguments = FIGURES[index]
        subprocess.run([sys.executable, str(HERE / script), *arguments], check=True)


if __name__ == "__main__":
    main()
