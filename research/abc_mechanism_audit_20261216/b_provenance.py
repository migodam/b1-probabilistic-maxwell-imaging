"""Optional local source check for manuscript labels. No experimental input is modified."""
from b_inputs import *

def references():
    tap=R/'tap_tcm_hardware_codesign_flagship_20261213'
    manuscript=R/'paper_b_static_pltcm_tap'
    pths=[manuscript/'make_paper_b_figs_v2.py',manuscript/'paper_b_pltcm_codesign.tex',
          PRE/'data/balanced.csv',OLD/'extract.py',tap/'HARDWARE_ZH.md',tap/'data/plans.json']
    frozen=json.loads((OLD/'locked/designs.json').read_text())
    raw=json.loads((tap/'data/plans.json').read_text())
    for n in LAYOUTS:
        plan=PRE/f'data/high/{n}/plan.json'
        pp=PRE/f'projection/data/sphere_{n}.json'
        pths.extend([plan,pp])
        assert frozen[n]['original']==raw[n]
        assert frozen[n]['plan']==json.loads(plan.read_text())
        earlier=json.loads(pp.read_text())
        for mode,tag in zip(MODES,('E','H','S')):
            expected=next(row for row in csvrows(OLD/'data/previous_schedule.csv') if row['solver']=='RWG' and
                          row['layout']==n and row['background']=='sphere' and row['assembly']==mode)
            assert earlier[tag+'_rank']==int(expected['rank'])
        pooled=next(row for row in csvrows(PRE/'data/balanced.csv') if row['id']==n)
        for bg,k in [('sphere','rank'),('empty','empty')]:
            record=next(row for row in csvrows(OLD/'data/metrics.csv') if row['solver']=='RWG' and row['layout']==n and
                     row['schedule']=='plan' and row['background']==bg and row['assembly']=='known')
            assert record['rank']==pooled[k]
    rows=[]
    for p in pths:
        data=p.read_bytes()
        rows.append(dict(file=p.relative_to(ROOT).as_posix(),bytes=len(data),blake2b_128=digest(data)))
    write('provenance',rows)
    print('Verified manuscript label sources, both original and pooled commands, ranks and modes')
if __name__=='__main__':references()
