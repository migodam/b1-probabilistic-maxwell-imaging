"""Snapshot only whole run pairs and attempt logs for local post-seal scoring."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    p.add_argument("--logs-only", action="store_true")
    p.add_argument("--initial")
    p.add_argument("--cases", help="Comma-separated case IDs")
    args = p.parse_args()
    top = args.results
    receipts = []
    if not args.logs_only:
        for receipt in (top/"runs").glob("*.json"):
            case, arm, initial, steps = receipt.stem.split("__")
            if args.initial and initial != args.initial:
                continue
            if args.cases and case not in args.cases.split(","):
                continue
            if receipt.with_suffix(".npz").is_file():
                receipts.append(receipt)
    with ZipFile(args.output, "w", compression=ZIP_STORED) as archive:
        for receipt in sorted(receipts):
            for path in (receipt, receipt.with_suffix(".npz")):
                archive.write(path, path.relative_to(top).as_posix())
        for log in sorted(top.glob("queue*.jsonl")):
            archive.write(log, ("dispatch/xinan_" + log.name))
        for pattern in ("console_xinan*.log", "xinan_affinity_*.json"):
            for log in sorted(top.glob(pattern)):
                archive.write(log, ("dispatch/" + log.name))
    print({"complete_run_pairs": len(receipts), "output_bytes": args.output.stat().st_size})


if __name__ == "__main__":
    main()
