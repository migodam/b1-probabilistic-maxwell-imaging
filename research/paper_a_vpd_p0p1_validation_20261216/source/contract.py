"""Public, training-only acquisition design and run tables."""
from field import *
from collections import Counter
SIZES=('F16','F4','A10','A12','A20','Join')
ARMS=['DBIM','Hop','CIE','CSI','Port','Soft','Both','Split']
def specimens(label):
    if label=='phase':
        for q in (30,100,300,1000):
            for i in (0,-11,-12,-13):
                yield q,[(i,q,e,s) for e in (4,6,9,12) for s in (40,50,60,70,np.inf)]
    else:
        for j,e in enumerate((6,9,12)):
            yield QMAIN,[(i,QMAIN,e,SNR) for i in range(j*4+1,j*4+5)]
def basename(i,q,e,s):
    return 'i%d_q%d_e%d'%(i,q,e)
def oid(label,b,j,size):
    return 'p3pec13_%s_b%02d_r%02d_%s'%('primary' if label in ('hardware','ablation','reverse') else label,b,j,size)
def lines():
    # GF(4)=GF(2)[a]/(a^2+a+1), integers denote polynomial coefficients
    def mult(x,y):return (0,x,(x<<1)^(7 if x>=2 else 0),(x<<1)^(7 if x>=2 else 0)^x)[y]
    g=[[4*x+(mult(m,x)^b) for x in range(4)] if m!=4 else [4*b+y for y in range(4)] for b in range(4) for m in [0,4,2,1,3]]
    counts=Counter(tuple(sorted([x,y])) for line in g for x in line for y in line if x<y)
    assert len(counts)==120 and set(counts.values())=={1}
    return np.array(g)
def groups(size):
    return lines()[:dict(F4=1,A10=10,A12=12,A20=20,Join=20)[size]]
def subset(S,ix):
    return S[...,ix[:,:,None],ix[:,None,:]]
def arms(label,b):
    methods=[(a,'F16') for a in (ARMS if label=='primary' else ['DBIM','Hop','Port','Split','CIE'])]
    if label=='reverse':methods=[('Reverse','F16')]
    if label=='ablation':methods=[(a,'F16') for a in ['Reset','First','Last']]
    if label=='hardware':methods=[('Split',k) for k in SIZES[1:]]
    n=b%len(methods)
    return methods[n:]+methods[:n]
def stem(b,method,size):
    return 'b%02d_%s_%s'%(b,method,size)
def trainfile(label,b,size):
    return ROOT/('obs_'+('primary' if label in ('hardware','ablation','reverse') else label))/('b%02d_%s.npz'%(b,'A20' if size=='Join' else size))
def counts(label):return 16 if label=='phase' else 3
def dim(label):return 6 if label=='phase' else 8

