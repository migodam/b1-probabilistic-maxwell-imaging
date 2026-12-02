"""Score each Route B cohort once its frozen online outputs have returned."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
from shlex import join
from subprocess import run
import sys
from time import sleep
from datetime import datetime, timezone


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
SCRIPT = STUDY / "routeb_score.py"
MAC_CONTRACT = STUDY / "FROZEN_MAC.json"
RTX_PLAN = HERE / "plan.freeze.json"
RTX_PAIRS = ("pde_hard:fourier_hard", "pde_soft:fourier_soft",
             "fourier_hard:fourier_unanchored_hard", "pde_hard:classic_hard", "pde_hard:dbim",
             "pde_soft:dbim")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def report(event, *fields):
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), event, *fields, flush=True)


def _pairs(labels):
    return [value for label in labels for value in ("--pair", label)]


def planned_groups():
    mac, gpu = read(MAC_CONTRACT), read(RTX_PLAN)
    for queue in mac["observations"]:
        run_root = STUDY / "online"
        yield dict(name=queue, root=run_root, receipt=run_root / f"{queue.upper()}_RECEIPT.json",
                   contract=MAC_CONTRACT, arms=mac["arms"],
                   scope=["--queue", queue],
                   pairs=_pairs(mac["primary_comparisons"] + mac["cross_framework_comparisons"]),
                   curves=True, mac=True)
    for job in gpu["jobs"]:
        run_root = HERE / "returned" / gpu["revision"]
        name = job["label"]
        arms = list(dict.fromkeys(Path(item).stem for item in job["expected_outputs"]))
        yield dict(name=name, root=run_root, receipt=run_root / name / "EXECUTION_COMPLETE.json",
                   contract=RTX_PLAN, arms=arms, scope=["--plan", str(RTX_PLAN), "--job", name],
                   pairs=_pairs(RTX_PAIRS), curves=False, mac=False)


def commands(group, online_receipt):
    root = group["root"]
    score_root = STUDY / "scoring" / group["name"]
    seal = score_root / "PREDICTION_SEAL.json"
    begin = [sys.executable, "-B", str(SCRIPT)]
    end = ["--run", str(root), "--seal", str(seal)]
    selection = ["--contract", str(group["contract"]), *group["scope"],
                 "--arms", *group["arms"], *group["pairs"]]
    if group["mac"] and not online_receipt["complete"]:
        selection.append("--allow-missing")
    paths = ["--out", str(score_root)]
    if group["curves"]:
        paths.append("--material-curves")
    return seal, score_root / "summary.json", begin + ["seal", *end, *selection], begin + ["score", *end, *paths]


def checked(command):
    for attempt in (1, 2):
        report("RUN", attempt, join(command))
        result = run(command, cwd=STUDY, check=False)
        if result.returncode == 0:
            return
        report("SCORE_COMMAND_FAILED", result.returncode, attempt)
        if attempt == 1:
            sleep(30)
    raise RuntimeError(f"Offline scorer returned {result.returncode}: {join(command)}")


def watch():
    os.nice(5)
    report("START", os.getpid(), sys.executable)
    pending = {group["name"]: group for group in planned_groups()}
    failed = []
    while pending:
        progressed = False
        for name, group in list(pending.items()):
            marker = group["receipt"]
            if not marker.is_file():
                continue
            progressed = True
            try:
                seal, summary, seal_cmd, score_cmd = commands(group, read(marker))
                if not summary.is_file():
                    if not seal.is_file():
                        checked(seal_cmd)
                    checked(score_cmd)
                proof = read(summary)
                if proof["arms"] != group["arms"]:
                    raise ValueError(f"Existing scoring scope differs from frozen arms: {summary}")
                report("COMPLETE", name, json.dumps(proof["candidate_status"], ensure_ascii=False))
            except (OSError, ValueError, RuntimeError) as error:
                failed.append(name)
                report("PENDING_MANUAL_RECOVERY", name, repr(error))
            del pending[name]
        if pending and not progressed:
            sleep(45)
    report("END", json.dumps(dict(failed=failed)))
    return int(bool(failed))


if __name__ == "__main__":
    with (HERE / "offline_scoring.lock").open("a") as lease:
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise SystemExit(watch())
