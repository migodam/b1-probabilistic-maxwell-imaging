"""Independent X1-X3 check using explicit stamps and archived five-anchor charts."""
from settings import ROOT,WORK,np,table,json
from functools import lru_cache

@lru_cache(maxsize=2)
def outside(n):
    jw=2j*np.pi*np.linspace(.5e9,4.e9,141)[:,None]
    p=np.arange(n)
    Z=np.zeros((3,len(jw),n,n),complex)
    Z[0,:,p,p]=(50/(103+91*p))[:,None]
    Z[1,:,p,p]=(50/(330-21*p)+50*jw*(.25+.13*p)*1e-12).T
    Z[2,:,p,p]=(50/(600+22*p))[:,None]
    y=50/(194+jw[:,0]*2.1e-9+1/(jw[:,0]*.65e-12))
    for k in range(n if n==4 else 1):
        e=(np.eye(n)[k]-np.eye(n)[(k+1)%n])
        Z[2]+=y[:,None,None]*np.outer(e,e)
    return Z

@lru_cache(maxsize=18)
def reference(path):
    with np.load(path,allow_pickle=False) as z:
        a,k,q=(z['legal_chart_'+s] for s in ('a','k','q'))
        A=z['legal_characterized_board'][:,0]
        known=z['legal_known_anchors'][:,[4,3,4]].transpose(1,0,2,3)
    return a,k,q,A,known

def independent(x,path):
    a,k,q,A,known=reference(path)
    n=x.shape[-1]
    # Same Schur complement, using direct inverses and both transfer blocks.
    def S(y):
        return A[:,:n,:n]-A[:,:n,n:]@np.linalg.inv(A[:,n:,n:]+y)@A[:,n:,:n]
    D=S(x+outside(n))-S(x)+known
    return a+k@np.linalg.inv(q+D)@k.swapaxes(-1,-2)

def check():
    cases=ROOT/'.artifacts'/'port_maxwell_full_audit_remediation_20261211'/'b_regime3'/'cases'
    manifest=json.loads((WORK/'closed.json').read_text())
    loads=json.loads((WORK/'vault'/'labels.json').read_text())
    rows=[]
    for r in loads:
        path=cases/r['source']/'matched.npz'
        if not path.is_file():continue
        with np.load(WORK/'pred'/(r['id']+'.npz'),allow_pickle=False) as z:
            for m in manifest['methods']:
                x=z[m+'_q']
                y=z[m+'_X']
                computed=independent(x,path)
                diff=np.max(abs(computed-y),axis=(1,2,3))
                rows.append(dict(id=r['id'],method=m,d1=diff[0],d2=diff[1],d3=diff[2],peak=np.max(diff)))
    if rows:
        table('X_check.csv',rows)
        print('Checked archived X predictions',len(rows),'max abs',max(r['peak'] for r in rows))
if __name__=='__main__':check()
