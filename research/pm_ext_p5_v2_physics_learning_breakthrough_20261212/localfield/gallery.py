"""Interactive slices and complex waves. Reuse the validated measurement codec."""
from evaluate import *
from importlib.util import spec_from_file_location,module_from_spec
def codec():
    f=spec_from_file_location('prior_gallery',U/'denoise/gallery.py')
    p=module_from_spec(f)
    f.loader.exec_module(p)
    return p
GROUPS={
 'old':list(zip(TARGETS,'四立方体 偏心核壳 空心立方体 双立方体 交叉棒 渐变壳'.split())),
 'seam':[(f'seam{i:02}',n) for i,n in enumerate('透镜形气缝 环带气缝 鞍形气缝 偏心薄透镜 弯曲细丝 偏心夹层'.split())]}
def build():
    verify()
    p=codec();s=records('scores')
    groups={};count=0;pace=timer()
    for group,items in GROUPS.items():
        groups[group]=[]
        for n,name in items:
            pace()
            pack=p.Sample()
            with np.load(truthfile(group,n)) as v:
                item=pack.reference(n,name,v)
                if group=='seam':
                    m=np.argwhere(v['roi_mask'])
                    item['center']=m[np.argmin(np.sum((m-m.mean(0))**2,axis=1))].tolist()
                for db in (70,80):
                    row=item[str(db)]=pack.observation(v,db)
                    for arm in (['A','M','C','X','RAW','CAL'] if group=='old' else ['A','X','C','R_A','R_X','R_C']):
                        values=[float(unique(s,group=group,target=n,snr=db,arm=arm)[k]) for k in p.FIELDS]
                        x,f,h1,h2=estimates(group,n,db,arm)
                        records_at_point={'U_x':x,'U_material':f,'U_h1':h1,'U_h2':h2}
                        row['methods'][arm]=pack.prediction(records_at_point,'U',values)
                        count+=1
            groups[group].append(pack.finish(item))
    assert count==144
    text=json.dumps(groups,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    template=(D/'gallery.template.html').read_text()
    assert template.count('__GALLERY_DATA__')==1
    (D/'gallery.html').write_text(template.replace('__GALLERY_DATA__',text))
    print('interactive material and wave views',count)
if __name__=='__main__':build()
