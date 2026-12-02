"""Secondary OS guard for offline read-only access to scored inputs."""
from __future__ import annotations
import argparse
from pathlib import Path
import subprocess
import sys

from run_online import ROOT, profile_for


def run(public, private, predictions, threshold, scores, workers):
    names = tuple(Path(p).resolve() for p in (public,private,predictions,threshold,scores))
    public, private, predictions, threshold, scores = names
    p = scores.parent/'offline.sb'
    p.write_text(profile_for([], deny_write=(public,private,predictions,threshold,ROOT/'code')))
    cmd = ['/usr/bin/sandbox-exec','-f',str(p),sys.executable,'-B',str(ROOT/'code'/'score.py'),
           'blind', *map(str,names),'--workers',str(workers)]
    subprocess.run(cmd,check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for arg in ('public','private','predictions','threshold','scores'):
        p.add_argument(arg,type=Path)
    p.add_argument('--workers',type=int,default=4)
    a = p.parse_args()
    run(a.public,a.private,a.predictions,a.threshold,a.scores,a.workers)
