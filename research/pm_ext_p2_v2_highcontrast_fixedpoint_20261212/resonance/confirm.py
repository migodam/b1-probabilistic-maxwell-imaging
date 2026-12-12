"""Predeclared hollow-cube replication, reusing the frozen solver without a shape hint."""
import subprocess
from run import *
import grade
def acquire_batch():
    import acquire
    acquire.FRESH=(('hollow',12),)*10
    acquire.SEED_SHAPE=46233000
    acquire.SEED_WAVE=56192000
    original=acquire.definition
    def with_id(cohort,i):
        return (f'challenge{i:02d}',*original(cohort,i)[1:])
    acquire.definition=with_id
    acquire.generate('challenge')
    bundle('challenge')
def main():
    if '--acquire' in sys.argv:acquire_batch();return
    if not (ROOT/'challenge/manifest.csv').exists():
        subprocess.run([sys.executable,'-B','-u',__file__,'--acquire'],check=True)
    if '--score' in sys.argv:
        grade.run_grade(ROOT/'confirm','challenge')
        bundle('confirm')
        return
    if not (ROOT/'confirm/sealed.json').exists():
        methods=protocols('blind')
        del methods['SweepPort']
        methods['BareLM']=('surface','BareLM',20,32,'timed')
        batch('confirm','challenge',arms=methods)
    subprocess.run([sys.executable,'-B','-u',__file__,'--score'],check=True)
if __name__=='__main__':main()

