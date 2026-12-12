"""Use the same renderer as the main study, restricted to Fresnel."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from render import PAGES,ROOT,render
if __name__=='__main__':
    for src,(dest,title) in PAGES.items():
        if src.startswith('fresnel/'):render(ROOT/src,ROOT/dest,title)
