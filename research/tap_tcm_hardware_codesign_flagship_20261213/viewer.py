"""Standalone reader. Index order x,y,z. No data fetched at runtime."""
from atlas import *
def encode():
    arms=['truth','VV','S1','S2','S3','VVstrong','shapeS2','shapeS3','S3fine']
    pool={}
    for key in ['new','confirm','old']:
        fam=families(key);X,ids=acquire.truth(key);pool[key]=[]
        for j,(ref,id) in enumerate(zip(X,ids)):
            rr={}
            for arm in arms:
                if arm=='S3fine' and key!='new' or arm.startswith('shape') and key=='old':continue
                x=case(arm,key,j);mr={}
                if arm!='truth':
                    if arm.startswith('shape'):v=next(i for i in rows(d.ROOT/f'shape/data/grades_{key}.csv') if i['id']==id and i['arm']==arm[-2:])
                    else:v=rows(d.DATA/f"fits/{arm[:2]}_main_{key}_{'n10' if arm=='S3fine' else ('corrected' if arm=='VVstrong' else 'primary')}_empty/scores.csv")[j]
                    mr={k:float(v[k]) for k in ('rel','IoU','H','O','H_own','O_own','H_obs','O_obs','projection','volume','inside','bg_rms')}
                rr[arm]={'n':len(x),'a':(x.ravel()*10000).round().astype(int).tolist(),'m':mr}
            pool[key].append({'id':id,'type':fam[j],'sets':rr})
    return pool
if __name__=='__main__':
    doc=(d.ROOT/'viewer.template').read_text().replace('@@PAYLOAD@@',json.dumps(encode(),separators=(',',':'))).replace('@@COLOR@@',json.dumps((cm(np.linspace(0,1,256))[:,:3]*255).round().astype(int).tolist()))
    (d.ROOT/'explore.html').write_text(doc)

