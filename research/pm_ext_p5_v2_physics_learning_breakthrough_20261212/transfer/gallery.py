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
 'trans':[(f'trans{i:02}',n) for i,n in enumerate('斜叉盲管 菱截折道 分合双腔 上下交叉针 三层斜帆 经纬四带'.split())]}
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
                if group=='trans':
                    m=np.argwhere(v['roi_mask'])
                    item['center']=m[np.argmin(np.sum((m-m.mean(0))**2,axis=1))].tolist()
                for db in (70,80):
                    row=item[str(db)]=pack.observation(v,db)
                    for arm in (['A','M','C','X','L','V','RAW','CAL'] if group=='old' else ['A','X','L','V','C']):
                        values=[float(unique(s,group=group,target=n,snr=db,arm=arm)[k]) for k in p.FIELDS]
                        x,f,h1,h2=estimates(group,n,db,arm)
                        records_at_point={'U_x':x,'U_material':f,'U_h1':h1,'U_h2':h2}
                        row['methods'][arm]=pack.prediction(records_at_point,'U',values)
                        count+=1
            groups[group].append(pack.finish(item))
    assert count==156
    text=json.dumps(groups,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    template=(D/'gallery.template.html').read_text()
    assert template.count('__GALLERY_DATA__')==1
    (D/'gallery.html').write_text(template.replace('__GALLERY_DATA__',text))
    print('interactive material and wave views',count)
if __name__=='__main__':build()
