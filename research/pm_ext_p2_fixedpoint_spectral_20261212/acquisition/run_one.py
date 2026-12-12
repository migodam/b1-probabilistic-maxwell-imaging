"""Collect selected fine-grid frequencies with disjoint checkpoint paths."""
from fine import *

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("n",type=int,choices=[24,32])
    parser.add_argument("parent",choices=PARENTS)
    parser.add_argument("frequencies",nargs="+",type=float,choices=FREQUENCIES)
    parser.add_argument("--dest", type=Path, default=OUTPUT)
    parser.add_argument("--source", type=Path, default=INPUT)
    args=parser.parse_args()
    run=args.dest if args.n==24 else args.dest/"ref32"
    if not (run/"legal/design.npz").exists():
        run=prepare(args.source,args.dest,args.n)
    for freq in args.frequencies:
        solve_one(run,args.n,args.parent,freq)
    if all((run/"checkpoints"/f"{args.parent}_high_{f:.2f}.npz").exists() for f in FREQUENCIES):
        generate(run,args.n,args.parent)
