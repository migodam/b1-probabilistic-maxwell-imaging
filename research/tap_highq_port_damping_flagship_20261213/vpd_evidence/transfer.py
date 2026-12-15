"""Single-start follow-up: empty-calibrated and uncorrected Yee data in the integral solver."""
from basin import *
from field import ROOT,save_csv
from numpy.linalg import norm
from yee import angles
A=ROOT/'vpd_evidence'
def main():
    out=A/'yee'
    start=np.full((1,2),.025)
    with np.load(A/'balls'/'packets.npz') as obs:
        freq=obs['f'];field=Resonator(freq)
        target=(obs['clean']-ZERO*I)/GAIN
    cache=field.solve(start,[0,1,2])
    rows=[];preds=[];gaps=[]
    for n in (40,60,80):
        signal=[];free=[]
        for j in range(3):
            with np.load(out/('yee%d_%d.npz'%(n,j))) as r:
                signal.append(r['T']);free.append(r['T0'])
            e=free[-1]-field.blank[j]
            d=np.diag(np.diag(e))
            gaps.append(dict(n=n,tone=j,base=norm(field.blank[j]),total_S=norm(GAIN*e)/norm(cal(field.blank[j])),
                diagonal=norm(d),off_diag=norm(e-d),relative=norm(e)/norm(field.blank[j]),
                **angles(target[j],cache[0][0,j],cache[1][0,j])))
        signal=np.asarray(signal);free=np.asarray(free)
        for mode,y in [('raw',signal),('blank',signal-free+field.blank)]:
            for tag,ix in BANDS.items():
                for name,h,fixed in METHODS+([('Reverse',0.,False)] if len(ix)==2 else []):
                    begin=perf_counter()
                    path,g,pred,ok,val=run(field,y,ix,start,cache,name,h,fixed)
                    raw=norm(pred[0]-y[ix])/norm(signal[ix]-free[ix])
                    index=len(preds)
                    preds.append(path[:,0])
                    rows.append(dict(n=n,mode=mode,band=tag,method=name,id=index,wave=raw,
                        c1=path[-1,0,0],c2=path[-1,0,1],g1=g[0,0],g2=g[0,1],wall=perf_counter()-begin))
    np.savez_compressed(out/'predict.npz',paths=preds)
    with np.load(A/'balls'/'packets.npz') as obs:truth=obs['chi']
    for row in rows:
        x=preds[row['id']][-1]
        row['err']=norm(x-truth)/norm(truth)
        row['passed']=int(row['err']<.20 and row['wave']<.10)
        g=np.array([row['g1'],row['g2']])
        a=truth-start[0]
        row['cosine']=-g@a/norm(g)/norm(a)
    save_csv(out/'transfer.csv',rows);save_csv(out/'background.csv',gaps)
if __name__=='__main__':main()
