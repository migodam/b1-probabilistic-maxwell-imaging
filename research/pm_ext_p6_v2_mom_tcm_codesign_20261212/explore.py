"""Self-contained, specimen-indexed three-plane viewer with common contrast units."""
from aggregate import *
import matplotlib as mpl
def main():
    p=np.load(ROOT/'kernel/data/parents.npz')
    fields=lambda x:np.round(x.reshape(6,-1)*10000).astype(int).tolist()
    dataset=dict(ref=fields(p['fine']),map=(mpl.colormaps['magma'](np.linspace(0,1,256))[:,:3]*255).astype(int).tolist(),tests={})
    for label,b,ref,m,tag in [
            ('主网　5³ 反演 / 6³ 生成','E',6,5,'n5_r1_l150_main'),
            ('介质加密　6³ / 8³','E',8,6,'n6_r1_l150_main'),
            ('母材料　6³ / 12³','E',12,6,'n6_r1_l150_main'),
            ('细金属重标定　5³ / 6³','G',6,5,'n5_r1_l150_fine'),
            ('半正则　5³ / 6³','E',6,5,'n5_r0.5_l150_main'),
            ('双正则　5³ / 6³','E',6,5,'n5_r2_l150_main')]:
        data=dict(n=m,arms=[])
        for a in ['baseline','original','mobile','combined']:
            folder=ident(b,a,ref)
            fit=np.load(folder/(tag+'.npz'));gt=np.load(folder/'offline.npz')
            j=1
            out=np.load(folder/'oob.npz')
            e=np.load(folder/(tag+'_reads.npz'))
            hmod=fit['h'][:,j]-gt['h'][:,j];fmod=e['out']-out['s']
            def pair(x):return np.round(np.stack([x.real,x.imag],axis=1)*1e6,4).tolist()
            value=results(b,a,ref,tag)
            data['arms'].append(dict(x=fields(fit['x']),metrics=value[:,:9].tolist(),h=pair(hmod),out=pair(fmod)))
        dataset['tests'][label]=data
    template=(ROOT/'explore.template').read_text()
    (ROOT/'explore.html').write_text(template.replace('DATA_EMBED',json.dumps(dataset,separators=(',',':'),allow_nan=False)))
if __name__=='__main__':main()
