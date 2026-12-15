"""Lumped switch impedances attached to distributed Yee gap voltages."""
from common_em import *

I=np.eye(2)
B=np.array([[1.,-1.],[-1.,1.]])
def controls(ghz):
    jw=2j*np.pi*ghz*1.e9
    on=1.6+jw*.55e-9
    off=jw*.55e-9+1./(1.e-9+jw*40.e-15)
    def term(z):return 1./(50.+z)*I
    def label(z):return np.diag(1./(np.array([28.,112.])+z))
    def bridge(z):return B/(82.+2*z)
    G0,G1=term(off),term(on)
    L0,L1=label(off),label(on)
    B0,B1=bridge(off),bridge(on)
    shunts={s:[2*G0,L0,B0] for s in (*CAL,*EXT)}
    shunts['g'][0]=G1+G0;shunts['2g'][0]=2*G1
    shunts['label'][1]=L1;shunts['bridge'][2]=B1
    series_a=1/(1/on+1/(24.9+off))
    series_b=1/(1/off+1/(24.9+on))
    extp=np.diag([1/(75.+jw*.34e-9),1/(48.+jw*.41e-9)])+B/(140.+jw*.35e-9)
    extq=np.diag([1/(60.+jw*.45e-9),1/91.+jw*.13e-12])+B/(92.+jw*.58e-9)
    Ydut=np.diag(1./(np.array([36.,82.])+jw*np.array([.32,.45])*1.e-9)
                  +jw*np.array([.47,.35])*1.e-12)+(1/135.+jw*.22e-12)*B
    return shunts,series_a,series_b,extp,extq,Ydut

def legal_loads(ghz):
    table,za,zb,extp,extq,_=controls(ghz)
    return dict(loads=np.stack([sum(table[s])-sum(table['off']) for s in CAL[:5]])*ZREF,
               za=za/ZREF,zb=zb/ZREF,extra_p=extp*ZREF,extra_q=extq*ZREF)

def terms(mesh,ghz,board,state):
    shunts,za,zb,extp,extq,Ydut=controls(ghz)
    P=mesh.pads
    if board=='bare':return 'q',[(P['t'],Ydut)]
    if board=='feed':return 'a',[(P['p'],I/ZREF)]
    if state=='isolation':return 'a',[(P['p'],I/ZREF),(P['q'],I/ZREF),(P['t'],Ydut)]
    # Distinct physical stamps preserve each unused branch, including every OFF arm.
    loc={'wall':('p','p','p'),'slot':('p','p','p'),'shift':('label','label','label'),
         'spread':('p','label','bridge')}[board]
    out=[(P[pin],load) for pin,load in zip(loc,shunts[state])]
    out+=[(P['p']-P['q'],I/(zb if state=='series' else za)),(P['t'],Ydut)]
    if state=='hold_p':out.append((P['p'],extp))
    if state=='hold_q':out.append((P['q'],extq))
    return 'a',out
