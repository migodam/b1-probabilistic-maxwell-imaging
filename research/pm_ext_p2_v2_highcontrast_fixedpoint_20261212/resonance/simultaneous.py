"""Intervention on frequency scheduling only. Generate an exact one-line ablation."""
from run import *
import surface,inverse,inspect,grade
def main():
    original=inspect.getsource(inverse.voxel)
    schedule='counts=[1,2,3,5,6,6]'
    assert original.count(schedule)==1
    changed=original.replace(schedule,'counts=[6]*6')
    # Isolated function namespace. Every existing solver on disk remains unchanged.
    box=vars(inverse).copy()
    exec(compile(changed,'<all frequencies ablation>','exec'),box)
    surface.voxel=box['voxel']
    key='allfreq'
    if not (ROOT/key/'sealed.json').exists():
        batch(key,'fresh',arms={m+'All':('surface',m,20,32,'timed') for m in ('Bare','Port')})
    grade.run_grade(ROOT/key,'fresh')
    bundle(key)
if __name__=='__main__':main()

