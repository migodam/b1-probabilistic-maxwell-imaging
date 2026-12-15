"""Air grid held fixed; alternate the diagonal of each current macro panel."""
from full import *
from overlay import replace
import mechanical,shape_check

def verify(n,l):
    ti=start()
    a=field_space(n,l)
    R,T,B=a.R,a.T,a.B
    # First exercise the same interpolation and integration on the diagonal
    # shared by the edge mesh. This should reproduce the original blocks.
    replace(a,False)
    rt=sp.linalg.norm(R-a.R)/sp.linalg.norm(R)
    tt=sp.linalg.norm(T-a.T)/sp.linalg.norm(T)
    fb=rel(a.B,B)
    assert max(rt,tt,fb)<1.e-9
    replace(a,True)
    strip=Strip(a)
    m=a.m;ns,nw=int(m['ns']),int(m['nw'])
    # Direct line flux orientation including the central mirror section.
    orientation=[]
    for row in np.where(strip.feed>0)[0]:
        i,j=np.where(strip.H[:,:,row]!=0)
        anchors=strip.tri[i,j]
        current=-anchors[:,0]*strip.H[i,j,row]/(2*strip.area)
        orientation.extend(current*(.024/nw))
    assert np.max(abs(np.asarray(orientation)-1.))<1.e-12
    signatures=[]
    for i in range(ns//2 if a.half else ns):
        for j in range(nw):
            tri=strip.tri[2*(i*nw+j)]
            main=bool(tri[2,0]>tri[0,0])
            signatures.append(int(main))
            assert main==bool((i+j+(ns//2 if a.half else 0))%2==0)
    row=dict(arm=n,level='A'+l,same_sheet=rt,same_trace=tt,same_feed=fb,
             feed_error=max(abs(np.array(orientation)-1)),diagonals=''.join(map(str,signatures)),**a.overlay_meta,**timer(ti))
    path=OUT/'local'/f'{n}_A{l}_overlay.json';path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(row,indent=2))
    print(row,flush=True)

def sequence(n,l,stages):
    if 'local' in stages:
        verify(n,l)
        build(n,l,branch='A')
        gc.collect()
    if 'full' in stages:
        a=setup(n,l,branch='A')
        for f in TONES:
            if (OUT/'log'/f'{n}_A{l}_{f}.json').is_file() and all(
                     outpath(n,'A'+l,f,bg).is_file() for bg in BACKGROUNDS):
                print('already solved',n,l,f,flush=True);continue
            solve_batch(a,f,False)
            gc.collect()
        del a;gc.collect()
    if 'dg' in stages:mechanical.compute(n,l,branch='A')
    if 'fd' in stages:shape_check.check(n,l,3000 if n=='S1' else 3500,branch='A')
    gc.collect()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--layouts',nargs='+',default=['S2','S1'],choices=['S1','S2'])
    p.add_argument('--grids',nargs='+',default=['2','5'],choices=['2','5','6','7'])
    p.add_argument('--stages',nargs='+',default=['local','full'],choices=['local','full','dg','fd'])
    args=p.parse_args()
    for l,n in itertools.product(args.grids,args.layouts):
        sequence(n,l,args.stages)
