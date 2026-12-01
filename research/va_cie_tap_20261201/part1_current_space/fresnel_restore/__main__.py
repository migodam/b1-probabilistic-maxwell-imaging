from argparse import ArgumentParser
from pathlib import Path

from .bundle import restore


def main():
    parser = ArgumentParser(
        description="Rebuild the 22 Part 1 Fresnel training and scoring observations"
    )
    parser.add_argument(
        "--raw-2001",
        type=Path,
        required=True,
        help="Directory containing the two official 2001 .exp files",
    )
    parser.add_argument(
        "--raw-2005",
        type=Path,
        required=True,
        help="Directory containing the three official 2005 .exp files",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("inputs/archive"),
        help="Portable training bundle to extend",
    )
    parser.add_argument(
        "--offline",
        type=Path,
        default=Path("fresnel_offline"),
        help="Separate local scoring archive",
    )
    args = parser.parse_args()
    summary = restore(args.raw_2001, args.raw_2005, args.bundle, args.offline)
    print(
        f"Restored {summary['observations']} Fresnel observations and {summary['holdout_splits']} local scoring splits"
    )


if __name__ == "__main__":
    main()
