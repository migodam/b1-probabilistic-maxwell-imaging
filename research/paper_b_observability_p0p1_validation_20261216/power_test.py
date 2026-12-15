"""One-sided lower information check with both calibration powers no larger than S1."""
from spectra import *
def run():
    echoes=cb.csvread(DATA/'echo16.csv')
    rows=[];levels=list(dict.fromkeys(r['solver'] for r in echoes))
    for level in levels:
        q=dataset('S2',level,'plan')
        values=[]
        for n in ('S1','S2'):
            g=[r for r in echoes if r['layout']==n and r['solver']==level and r['schedule']=='plan']
            if len(g)!=4:break
            assert [float(r['GHz']) for r in g]==list(FOUR)
            values.append(np.array([[float(r['primary']),float(r['secondary'])] for r in g]))
        if len(values)!=2:continue
        ratio=values[0]/values[1]
        power=np.minimum(1.,ratio.min(axis=1))
        assert np.all(values[1]*power[:,None]<=values[0]*(1+1e-13))
        wt=np.tile(np.repeat(np.sqrt(power),200),2)
        B=q['B']*wt[:,None];u,s,_=la.svd(B,full_matrices=False)
        for bg in ('empty','sphere'):
            for rule in (['known'] if bg=='empty' else ['known','removed','soft']):
                J=q[bg]*wt[:,None]
                if rule!='known':
                    k=(s>s[0]*1e-6) if rule=='removed' else 1.-1/np.sqrt(1+s*s/3.)
                    J=J-(u*k)@(u.T@J)
                m,_,_=curves(J)
                rows.append(dict(solver=level,background=bg,assembly=rule,**m,**{f'power_{f}':p for f,p in zip(FOUR,power)}))
    record('power_lower.csv',rows)
if __name__=='__main__':run()
