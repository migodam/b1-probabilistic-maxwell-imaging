"""Run the frozen Port–Maxwell DBIM policy on the registered observations."""

from argparse import ArgumentParser, Namespace
import json
from pathlib import Path

from run_campaign import FAMILIES, NOISE, OUT, run


HERE = Path(__file__).resolve().parent


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--cases", nargs="+", help="Registered parent material names")
    parser.add_argument("--pec-grid", type=int, choices=(14, 20), default=14)
    parser.add_argument("--noise", choices=tuple(NOISE), default="native")
    parser.add_argument("--budgets", nargs="+", type=int, choices=(12, 20), default=(12, 20))
    parser.add_argument("--exact", action="store_true", help="Use the matched zero-start Woodbury reference")
    parser.add_argument("--show", action="store_true", help="Print the policy for this combination")
    parser.add_argument("--out", type=Path, default=OUT / "standard")
    args = parser.parse_args()

    policy = json.loads((HERE / "canonical_solver.json").read_text())
    channel = "native" if args.noise == "native" else "replayed"
    chosen = {}
    for family in args.families:
        table = policy["routes"][family]
        if family == "pec":
            table = table[str(args.pec_grid)]
        chosen[family] = "zero_woodbury" if args.exact else table[channel]
    if args.show:
        print(json.dumps({"routes": chosen, "budgets_s": sorted(set(args.budgets)),
                          "pec_field_side": args.pec_grid, "noise": args.noise}, indent=2))
        return
    for family, method in chosen.items():
        run(Namespace(families=(family,), cases=args.cases, methods=(method,),
                      budgets=tuple(sorted(set(args.budgets))), pec_grids=(args.pec_grid,),
                      iterations=120, noise_levels=(args.noise,),
                      lane="main" if args.noise == "native" else "noise", out=args.out))


if __name__ == "__main__":
    main()

