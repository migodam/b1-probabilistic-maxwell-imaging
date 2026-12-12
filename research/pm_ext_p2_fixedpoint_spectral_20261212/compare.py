"""Cross-check full spectra and assemble one chart of paired data without choosing fits."""
from figures import *
import collections
import csv
import json
import numpy as np
LABELS={'four_cubes':'Four cubes','eccentric_core_shell':'Eccentric shell','hollow_cube':'Hollow cube',
        'two_cubes':'Two cubes','crossed_bars':'Crossed bars','graded_shell':'Graded shell',
        'eccentric_core_shell_high':'Eccentric, 6 / 9','hollow_cube_high':'Hollow, 9'}
def check():
    vals=table('spectrum3d')
    assert len(vals)==28
    report=[]
    for r in vals:
        load=int(r['reference']=='matched')
        stem=f"{r['case']}_{float(r['freq']):.1f}_{load}"
        with np.load(SRC/'spectra3d'/(stem+'.npz')) as raw:
            for key in raw.files:
                assert abs(max(abs(raw[key]))-float(r[key]))<1e-9
                if r[key+'_method']=='dense':
                    assert len(raw[key])==int(r['n'])
                else:
                    assert len(raw[key])==2 and max(float(r[key+'_res'+str(j)]) for j in (0,1))<1e-7
                if key=='pr':
                    assert abs(max(abs((1+raw[key])/2))-float(r['dr']))<1e-9
        assert float(r['stencil_fft_rel'])<2e-12 and float(r['rel_true_vie'])<1e-9
    for case in LABELS:
        a,b=[one(vals,case=case,freq=3,reference=r) for r in ['open','matched']]
        row=dict(case=case,n=a['n'])
        for key in ['born','cie6','cie1','pr','dr','norm_G','min_im']:
            row[key+'_open']=float(a[key]);row[key+'_matched']=float(b[key])
            row[key+'_delta']=float(b[key])-float(a[key])
        report.append(row)
    with (SRC/'support_pairs.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(report[0]));wr.writeheader();wr.writerows(report)
    return report
def radii(rows):
    fig,axs=plt.subplots(1,4,figsize=(13,4.25),layout='constrained',sharey=True)
    for j,(k,title) in enumerate([('born','a   Born'),('cie6','b   CIE, β = 6'),('cie1','c   CIE, β = 1'),('dr','d   Cayley-DR')]):
        a=axs[j]
        y=np.arange(8)
        a.axhspan(5.5,7.5,color='#eef4f7',zorder=-1)
        o=values(rows,k+'_open');t=values(rows,k+'_matched')
        a.hlines(y,np.minimum(o,t),np.maximum(o,t),color='#72808d',lw=1.55)
        a.scatter(o,y,facecolor='white',edgecolor=blue,s=52,lw=1.5,zorder=3,label='Open')
        a.scatter(t,y,marker='D',color=red,zorder=4,s=16,label='Matched')
        a.axvline(1,ls=':',color=dark,lw=1.3)
        a.set_title(title,loc='left')
        a.set_xlabel('Spectral radius')
        a.set_yticks(y,list(LABELS.values()))
        a.set_ylim(7.55,-.5)
        a.xaxis.set_major_locator(MaxNLocator(5))
        a.grid(True,axis='x')
        if j==0:a.legend(loc='upper right',ncol=1)
    save(fig,'support_pairs')
def crossmesh():
    v=table('paired_mesh_change')
    fig,axs=plt.subplots(2,3,figsize=(12,6.55),layout='constrained',sharey=True)
    for i,(budget,base) in enumerate([('scores','CIE-I'),('scores','Cayley')]):
        for j,(k,title) in enumerate([('rel_l2','Material'),('h1_contrast_relative','New probes'),('h2_contrast_relative','4.60 GHz')]):
            a=axs[i,j];ys=np.arange(8)
            rr=[one(v,budget=budget,base=base,target=case) for case in LABELS]
            u=values(rr,k+'_24')*100; w=values(rr,k+'_32')*100
            a.axhspan(5.5,7.5,color='#eef4f7',zorder=-1)
            a.hlines(ys,u,w,lw=1.1,color='#718397')
            a.scatter(u,ys,facecolor='white',edgecolor=blue,s=45,lw=1.4,zorder=3,label='24³')
            a.scatter(w,ys,color=red,marker='D',s=15,zorder=4,label='32³')
            a.axvline(0,color=dark,lw=1.2,ls='--')
            a.set_title(chr(97+i*3+j)+'   '+base+'   /   '+title,loc='left')
            a.set_yticks(ys,list(LABELS.values()))
            a.set_ylim(7.5,-.5)
            a.set_xlabel('Loaded minus open error (pp)')
            a.xaxis.set_major_locator(MaxNLocator(5))
            if j==1 and i==0:
                a.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.13))
    save(fig,'crossmesh')
if __name__=='__main__':
    if len(sys.argv)==1 or 'radius' in sys.argv:radii(check())
    if len(sys.argv)==1 or 'mesh' in sys.argv:crossmesh()
