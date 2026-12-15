"""Paired comparisons, static cavity parameters and failure intervals, offline only."""
from cases import *
from design import fld,L0,L1,R,freq,IX
from specimens import phases,edges
from score import write
from numpy.linalg import norm
import numpy as np
import csv,sys
def rows(name):
    with open(D/'tables'/(name+'.csv')) as f:return list(csv.DictReader(f))
def bykey(x):return (x['instrument'],x['band'],x['input'],x['method'],x['object'])
def audit(g):
    a=rows(g+'_results')
    direction=rows(g+'_directions')
    d={(u['instrument'],u['band'],u['input'],u['object'],float(u['delta']),u['estimate']):u for u in direction if int(u['tone'])<0}
    out=[]
    for r in a:
        if r['method'] in ['SDBIM','Reverse']:continue
        k=(r['instrument'],r['band'],r['input'],r['object'])
        h=float(r['peak']);v=d[(*k,h,'Fixed' if r['method']=='Frozen' else 'Dynamic')]
        p=d[(*k,0.,'Dynamic')]
        out.append(dict(object=r['object'],instrument=k[0],band=k[1],input=k[2],method=r['method'],peak=h,physical_cosine=p['cosine'],
           initial_cosine=v['cosine'],positive=int(float(v['cosine'])>0),joint=r['joint'],waves=r['waves'],fine_rel=r['fine_rel']))
    write(g+'_start_and_end',out)
def grid():
    base=rows('Y_results');other=rows('Y60_results')
    X=np.load(FOLD/'Y_images.npz')['x'];V=np.load(FOLD/'Y60_images.npz')['x']
    rr=[]
    for r,s,x,v in zip(base,other,X,V):
        assert bykey(r)[1:]==bykey(s)[1:]
        b=r['band'];j=IX[b];i=int(r['object'][1:])
        with np.load(offline('y60',i)) as z:
            d=(z['T']-z['T0'])[j];empty=z['nom'][j]
        key=f'yee_{b}_cal_{r["batch"]}'
        with np.load(FOLD/'replay'/fit(key,r['method']).name) as q:u=q['T'][int(r['row'])]-empty
        ratios=[]
        for w in [(slice(None,-1),slice(16,None)),(-1,slice(16))]:
            ratios.append(norm(u[w]-d[w])/norm(d[w]))
        rr.append(dict(object=r['object'],band=b,method=r['method'],L2_80=r['fine_rel'],L2_60=s['fine_rel'],
           H1_80=r['H1'],H2_80=r['H2'],H1_60=s['H1'],H2_60=s['H2'],H1_cross=ratios[0],H2_cross=ratios[1],
           joint_80=r['joint'],joint_60=s['joint'],joint_cross=int(int(r['material']) and max(ratios)<.30),
           peak_80=r['peak'],peak_60=s['peak'],relative_image_change=norm(x-v)/max(norm(x),1.e-30)))
    write('yee_paired_mesh',rr)
    write('yee_mesh_flips',[r for r in rr if len(set(map(int,[r['joint_80'],r['joint_60'],r['joint_cross']])))>1] or [dict(note='No changes')])
def failures():
    data={bykey(r):r for r in rows('H_results')}
    records=[];individual=[]
    def crossed(count):
        if count[0]<3:return 'below at zero'
        for i,n in enumerate(count):
            if n<3:return f'({levels[i-1]}, {levels[i]}]'
        return 'no crossing observed'
    for b in ('II','III'):
        for c in ('raw','cal'):
            for m in arms('ideal'):
                for family,levels,tags in [('phase_deg',[0,1,2,5],['ideal','phase1','phase2','phase5']),('length_mm',[0,.2,.5],['ideal','edge02','edge05'])]:
                    k=dict(band=b,input=c,method=m,axis=family)
                    W=[];J=[];first=[];back=[]
                    for i in range(1,7):
                        obj=f'H{i:02d}'
                        u=[data[t,b,c,m,obj] for t in tags]
                        j=[int(r['joint']) for r in u];w=[int(r['waves']) for r in u]
                        W.append(w);J.append(j)
                        m0='failed at zero' if not j[0] else ('retained' if all(j) else levels[j.index(0)])
                        if j[0] and not all(j):first.append(float(m0))
                        better=int(any(y>x for x,y in zip(j,j[1:])))
                        back.append(better)
                        individual.append(dict(**k,object=obj,values=' '.join(map(str,levels)),joint=' '.join(map(str,j)),
                            waves=' '.join(map(str,w)),first_joint_loss=m0,any_recovery=better))
                    n=np.sum(W,axis=0);h=np.sum(J,axis=0)
                    records.append(dict(**k,values=' '.join(map(str,levels)),joint=' '.join(map(str,h)),waves=' '.join(map(str,n)),
                        first_joint_loss=min(first) if first else ('no initial passes' if not h[0] else 'none observed'),
                        below_three_waves=crossed(n),nonmonotone_gains=sum(back)))
    write('hardware_intervals',records);write('hardware_paths',individual)
    comparisons=[]
    for (t,b,c,m,o),v in data.items():
        if c!='cal':continue
        raw=data[t,b,'raw',m,o]
        changes={a:float(v[a])-float(raw[a]) for a in ['fine_rel','fine_iou','H1','H2','joint','waves']}
        comparisons.append(dict(instrument=t,band=b,method=m,object=o,**changes))
    write('hardware_cal_minus_raw',comparisons)
def dimensions():
    pp=[]
    for m,L in [('original',L0),('extended',L1),('edge02',edges(.2)),('edge05',edges(.5))]:
        f=freq(L)
        line=dict(box=m,f110_GHz=f,**{d:a*100 for d,a in zip(['x_mm','y_mm','z_mm'],L)})
        for id in ['110','101','011','111','210','120']:
            x=1.49896229*norm(np.array(list(map(int,id)))/L)
            pp.append(dict(**line,mode=id,frequency_GHz=x,ratio=x/f,shift_in_nominal_widths=(x-freq(L1 if m=='extended' else L0))/freq(L1 if m=='extended' else L0)*300))
    write('geometry_modes',pp)
    write('phase_draw',[dict(port=i+1,**{f'phi_{k}_deg':np.rad2deg(phases(k)[i]) for k in [1,2,5]}) for i in range(18)])
    write('frequencies',[dict(box=n,band=b,index=k+1,role='train' if k!=6 else 'H2',ratio=R[j],GHz=R[j]*freq(L)) for n,L in [('original',L0),('extended',L1)] for b,ix in IX.items() for k,j in enumerate(ix)])
def generation():
    out=[];cost=[];allwaves=[]
    for t in TAGS+['y60','twin','yie']:
        for i in range(1,7):
            path=source(t,i)
            with np.load(path) as z:
                if not t.startswith('phase'):
                    cost.append(dict(instrument=t,object=iid(t,i),wall_s=float(z['wall']),host_peak_mib=float(z['rss']) if 'rss' in z else '',
                            original=str(path.relative_to(D))))
                if 'check' in z and not t.startswith('phase'):
                    for a,b in zip(z['f'],z['check']):
                        out.append(dict(instrument=t,object=iid(t,i),GHz=a,dof=int(b[0]),residual=b[1],reciprocity=b[2],sigma_max=b[3],build_s=b[4],solve_and_check_s=b[5]))
            with np.load(offline(t,i)) as z:
                for b,j in IX.items():
                    U=z[b+'S']; clean=fld.cal(z['T'][j[:-1]]);blank=fld.cal(z['T0'][j[:-1]]);nom=fld.cal(z['nom'][j[:-1]])
                    a=norm(clean-blank)
                    allwaves.append(dict(object=iid(t,i),instrument=t,band=b,echo=a,relative_empty_bias=norm(blank-nom)/a,
                       snr=20*np.log10(a/norm(U-clean)),H1_signal=abs(fld.GAIN)*norm((z['T']-z['T0'])[j[:-1],16:]),
                       H2_signal=abs(fld.GAIN)*norm((z['T']-z['T0'])[-1,:16]),seed=int(z['seed'])))
    write('integral_checks',out);write('generation_costs',cost);write('signals',allwaves)
    write('packet_costs',[dict(instrument=t,seconds=float((FOLD/'offline'/(t+'_packet.txt')).read_text())) for t in TAGS+['y60','twin','yie']])
if __name__=='__main__':
    for task in sys.argv[1:] or ['dimensions','generation','Y','Y60','E','E0','YI','H','grid','failures']:
        if task in ('Y','Y60','E','E0','H','YI'):audit(task)
        else:globals()[task]()
