"""Instrument-only diagnostics. Distinguish rigid background bias from a changed response."""
from cases import *
from design import fld,IX
from score import write
from specimens import phases
from numpy.linalg import norm
import numpy as np
def waves(tag,i,b):
    j=IX[b][:-1]
    with np.load(offline(tag,i)) as z:
        blank=fld.cal(z['T0'][j]);loaded=fld.cal(z['T'][j])
        d=z['T']-z['T0']
        return blank,loaded,{'F16':loaded-blank,'H1':fld.GAIN*d[j,16:],'H2':fld.GAIN*d[-1,:16]}
def main():
    rows=[];bounds=[];fails=[]
    for tag in [s for s in TAGS if pool(s)=='H' and s!='ideal']:
        for i in range(1,7):
            for b in IX:
                b0,s0,r0=waves('ideal',i,b)
                z,s,r=waves(tag,i,b)
                p=dict(instrument=tag,object=iid(tag,i),band=b)
                for ch in ['F16','H1','H2']:
                    d=r[ch];x=r0[ch]
                    A=np.vdot(x,d)/np.vdot(x,x)
                    row=dict(**p,ports=ch,echo_gain_dB=20*np.log10(norm(d)/norm(x)),
                            normalized_error=norm(d-x)/norm(x),relative_to_device=norm(d-x)/norm(d),
                            coherence=abs(np.vdot(x,d))/norm(x)/norm(d),
                            component_in_phase=A.real,quadrature=A.imag,orthogonal_fraction=norm(d-A*x)/norm(d))
                    rows.append(row)
                    if tag.startswith('phase'):
                        a=int(tag[-1]);phi=phases(a)
                        ang=phi[16:] if ch=='H1' else phi[:16]
                        factors=ang[:,None]+phi[:16]
                        err=norm(d-x*np.exp(1j*factors))/norm(x)
                        v=2*np.sin(a*np.pi/180)
                        assert row['normalized_error']<=v+1.e-12 and err<1e-11
                        bounds.append(dict(**p,ports=ch,phase_identity_error=err,bound=v,
                                   operator_norm=2*np.sin(np.max(abs(factors))/2),exact_relative_error=row['normalized_error']))
                fails.append(dict(**p,background=norm(z-b0)/norm(r0['F16']),
                     raw_error=norm(s-s0)/norm(r0['F16']),calibrated_error=norm(r['F16']-r0['F16'])/norm(r0['F16']),
                     denominators=norm(r['F16'])/norm(r0['F16'])))
    write('phase_identity',bounds);write('instrument_response',rows);write('instrument_bias',fails)
if __name__=='__main__':main()
