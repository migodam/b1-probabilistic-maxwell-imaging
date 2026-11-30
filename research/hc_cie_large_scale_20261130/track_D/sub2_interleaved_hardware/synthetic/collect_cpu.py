"""Return the already-running Windows shard only once it has closed."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import time
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--host", required=True)
    cli.add_argument("--identity", type=Path, required=True)
    cli.add_argument("--remote", default="D:/AI/HC_CIE_TRACK_D2_CPU")
    args = cli.parse_args()
    dispatch = HERE/"dispatch"
    run = HERE/"run"
    flags = ["-o","BatchMode=yes","-o","ConnectTimeout=8","-o","IdentitiesOnly=yes","-i",str(args.identity)]
    marker = args.remote.replace("/","\\")+r"\cpu_exit.txt"
    while True:
        poll = subprocess.run(["ssh",*flags,args.host,f'if exist "{marker}" type "{marker}"'], stdout=subprocess.PIPE, check=False)
        if poll.returncode==0 and poll.stdout.strip() in {b"0",b"1"}:
            break
        time.sleep(40)
    for name in ("cpu_invert.log", "cpu_previous_invert.log", "cpu_exit.txt", "cpu_extract.log", "cpu_return.log"):
        subprocess.run(["scp",*flags,f"{args.host}:{args.remote}/{name}",str(dispatch/name)], check=True)
    if poll.stdout.strip()==b"1":
        raise RuntimeError(f"Remote shard stopped. See {dispatch/'cpu_invert.log'}.")
    transfer = dispatch/"cpu_predictions.zip"
    partial = transfer.with_suffix(".partial.zip")
    subprocess.run(["scp",*flags,f"{args.host}:{args.remote}/{transfer.name}",str(partial)],check=True)
    partial.replace(transfer)
    with ZipFile(transfer) as received:
        received.extractall(run)
    print(f"Returned {transfer.stat().st_size} byte prediction and receipt bundle",flush=True)


if __name__ == "__main__":
    main()
