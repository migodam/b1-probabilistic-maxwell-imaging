"""Bookkeeping for the common parent fields, projected spectra and timings."""
from core import *
from certify import profile,jb
def ledger():
    archive=[];paid={};match=[];dual=[];checks=[]
    for p in sorted((WORK/'em').glob('*.npz')):
        tag,n,f=p.stem.split('_')
        m=load(p)
        for bg,k in [('empty',''),('sphere','8'),('sphere16','16')]:
            if 'z'+k not in m:continue
            if tag in ('VM16','V16') and k=='16':continue
            sid='pb_reference_'+('empty' if not k else 'sphere')
            archive.append(dict(dataset='pb_absolute_20261216',object_id=sid,observation_id=f'{sid}/{n}/{tag}/{f}/{bg}/ports',
                version='material-box potentials' if tag.startswith(('P','Q')) else 'surface and volume integral',
                path=f'.artifacts/{ROOT.name}/em/'+p.name,parent_or_note='原论文静态对照，已曝光。矩阵键 z'+k+'。'))
        mt=json.loads(str(m['meta'])) if 'meta' in m else {}
        if 'group' in mt:
            row=dict(branch='integral',group=mt['group'],layout=n,MHz=f,elapsed_s=mt['sec'],cpu_s=mt['cpu'],peak_MiB=mt['MiB'])
            key=(mt['group'],n,f)
            if key not in paid or paid[key]['elapsed_s']<mt['sec']:paid[key]=row
            match.append(dict(solver=tag,MHz=f,**mt))
        if 'replay' in m:checks.append(dict(solver=tag,layout=n,MHz=f,direct=float(m['replay'])))
        if tag=='RWG':
            mm=stamp(float(f)/1000)
            ref=original(n,mm/1000)
            dual.append(dict(layout=n,MHz=f,empty=rel(m['z'],ref[0]),ball16=rel(m['z16'],ref[1])))
    record('integral.csv',match);record('parent.csv',dual)
    if checks:record('interior_check.csv',checks)
    fees=list(paid.values())
    for directory,which in [('fem','field'),('enhanced','potential')]:
        for p in sorted((WORK/directory/'log').glob('S?_*.json')):
            a=read(p)
            if 'shared' not in a:continue
            z=a['shared']
            if len(p.stem.split('_'))!=3:continue
            fees.append(dict(branch=which,group=z['branches']+z['grid'],layout=z['arm'],MHz=z['frequency_mhz'],
                             elapsed_s=z['elapsed_s'],cpu_s=z['cpu_s'],peak_MiB=z['peak_mib']))
    record('costs.csv',fees)
    fe=list(csv.DictReader(open(ROOT/'fem/OBSERVATIONS.csv')))
    assert len(fe)==408
    ids=set()
    for item in fe+archive:
        key=item['observation_id']
        assert key not in ids
        ids.add(key)
    record('observations.csv',fe+archive)
    direct=[]
    for n in ARP:
        b=[]
        for f in FOUR:
            c,_,w=plan(n,f);m=profile('RWG',n,f,'sphere',True)
            u=jb.raw(f,m,c)[:,:,78:]*np.sqrt(w)[:,None,None]
            b.append(u.reshape(-1,120))
        metric=rel(d.real(np.vstack(b)),np.load(PREV/f'nominal/{n}.npz')['B'])
        assert metric<1e-6,metric
        direct.append(dict(layout=n,mechanical_and_circuit=metric))
    record('parent_tangent.csv',direct)
    print('observations',len(ids),'tangents',direct)
if __name__=='__main__':ledger()
