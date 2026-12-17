"""Five manuscript figures, companion tables and compact English captions, assembled from the CSV files."""
from paper_figures import *
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
from pypdf import PdfWriter,PdfReader,Transformation
import io,zipfile
W,H=612,792
x0=40;width=W-2*x0
ink='#112d44';quiet='#39536a'
figures=['E1_convergence','E2_geometry','E3_high_tau_gap','E4_complex_loss','E5_g3_phase_flip']
src=['E1_mesh_convergence','E1_converged_certs','E2_unified_table1','E2_unified_ablation','E3_high_tau','E4_lossy_certs','E5_g3_resonance_phase']
book=PdfWriter()
def source(file):return csvrows(DATA/(file+'.csv'))
def block(x,y,w,h,c):
    page.add_artist(Rectangle((x/W,1-(y+h)/H),w/W,h/H,facecolor=c,edgecolor='none',transform=page.transFigure,zorder=0))
def text(x,y,s,size=10,col=ink,bold=False,align='left'):
    return page.text(x/W,1-y/H,str(s),va='top',ha=align,fontsize=size,color=col,fontweight='bold' if bold else 'normal')
def paragraph(y,s,size=9.4,col=quiet,step=13.7,bold=False):
    t=text(x0,y,'',size,col,bold)
    renderer=page.canvas.get_renderer()
    line=''
    for word in s.split():
        test=(line+' '+word).strip()
        t.set_text(test)
        if t.get_window_extent(renderer).width>width*page.dpi/72:
            t.set_text(line);y+=step
            t=text(x0,y,word,size,col,bold);line=word
        else:line=test
    return y+step
def start(i,title,subtitle):
    global page,pic,trans,index
    index=i
    page=plt.figure(figsize=(W/72,H/72),dpi=144)
    text(x0,27,'PAPER B     /     RECONFIGURABLE MICROWAVE IMAGING CAVITIES',8.25,teal,True)
    text(W-x0,27,'E'+str(i)+'    /    05',8.25,teal,True,'right')
    block(x0,43,width,1.25,teal)
    text(x0,56,title,18.1,ink,True)
    h=paragraph(83,subtitle,9.65,quiet,13.3)
    pic=PdfReader(HERE/'figures'/(figures[i-1]+'.pdf')).pages[0]
    scale=min(1.08,width/float(pic.mediabox.width))
    if i==5:scale=.846
    size=float(pic.mediabox.height)*scale
    trans=Transformation().scale(scale,scale).translate((W-float(pic.mediabox.width)*scale)/2,H-h-size-13)
    return h+size+27
def table(y,title,columns,rows,weights,step=19,size=8.8):
    text(x0,y,title,10.,teal,True);y+=17
    widths=np.array(weights,dtype=float);widths=widths/widths.sum()*width
    xx=x0+np.r_[0,np.cumsum(widths)[:-1]]
    for i,r in enumerate([columns]+rows):
        assert len(r)==len(weights)
        block(x0,y,width,step,ink if not i else '#edf4f6' if i%2 else '#f8fafb')
        for j,(x,s,w) in enumerate(zip(xx,r,widths)):
            a=text(x+6 if j==0 else x+w/2,y+step/2-.55*size,s,(size-.25 if not i else size),
               'white' if not i else ink,not i,'left' if j==0 else 'center')
            assert a.get_window_extent(page.canvas.get_renderer()).width*72/page.dpi<w-1,(i,s,w)
        y+=step
    return y+10
def end(y,note,fsource):
    y=paragraph(y,note,9.25,quiet,13.3)
    print(index,'bottom',round(y),flush=True)
    assert y<=742
    block(x0,752,width,.65,'#b7cbd1')
    text(x0,761,fsource,7.85,quiet)
    text(W-x0,761,'E'+str(index),7.85,teal,True,'right')
    stream=io.BytesIO()
    page.savefig(stream,format='pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(page)
    out=PdfReader(stream).pages[0]
    out.merge_transformed_page(pic,trans)
    book.add_page(out)
def f(x,n=4):return f'{float(x):.{n}f}'
def select(r,*cols):return [r[k]for k in cols]
def sequence(r,*keys):return ' / '.join(select(r,*keys))
modes={'known':'Known','removed':'Eliminated','soft':'Soft, L = 3I'}
labels={'RWG':'RWG','P7':'P7','J22':'22 × 4','J18':'18 × 3'}
def cert_rows(doc):
    return [[labels[r['case']],modes[r['assembly']],r['S1_plan'],f(r['S1_bound'],6),r['cap'],r['S2_plan'],r['S2_odd'],f(r['S2_sigma_same_mode_cap_plus1'],5)]for r in source(doc)]
cert_header=['Model','Assembly','S1 plan','S1 bound','Cap','S2 plan','S2 odd','First past cap']
cert_width=[60,85,59,86,41,57,56,89]
y=start(1,'Finite-width excitation and strip refinement',
'The S2 sphere spectrum changes by 1.75% from 18 × 3 to 22 × 4. The drift from reversing all diagonals decreases with refinement, while the alternating triangulation shows a rebound.')
y=paragraph(y,'Fig. E1. (a) Relative changes in the tuned 12-port matrix, active waves and 512-value spectrum. (b) Diagonal changes at fixed commands. (c) Eliminated S2 spectra with common echo targets. The shaded strip marks the S1 cap.',9.15)+10
rows=[]
for n,bg in product(LABEL,['empty','sphere']):
    v=[q for q in source(src[0]) if q['layout']==n and q['background']==bg and q['MHz']=='0']
    def rr(k,t):return one(v,contrast=k,reference=t)
    def seq(r,cols):return ' / '.join(f(100*float(r[c]),2) for c in cols)
    rows.append([n+' '+bg,*[seq(rr('finite_refine',t),['S12_rel','SA_rel','sigma512_rel'])for t in ['F14','F18']],
       f(100*float(rr('FEM18_vs_RWG18','F18')['sigma512_rel']),2)])
y=table(y,'Paired four-tone change (%)     /     12-port  ·  active  ·  spectrum',
       ['Layout','14 × 2 to 18 × 3','18 × 3 to 22 × 4','FEM vs 18 × 3, spectrum'],rows,[90,144,144,154],18.3)
y=table(y,'Equal-echo certificates at unit threshold',cert_header,cert_rows(src[1]),cert_width,18.4)
end(y,'The feed spans 2.1413747 mm at all three resolutions with ten wall divisions per side. Each tone uses 20 distinct codes with total dwell 20 and minimum dwell 0.035. The original 3.15 GHz target is infeasible for S1. Both echoes are reduced by 12.3475593% on both fine meshes. The other three targets are unchanged. The eliminated S2 singular values at index 52 are 1.67216 and 1.78011. No continuum error bound is claimed.',src[0]+'.csv     /     '+src[1]+'.csv')
y=start(2,'Geometry and shared assembly uncertainty',
'At unit threshold, S2 retains 63 directions after eliminating 120 shared assembly variables. Even with known assembly, S1 admits at most 52. The eliminated S2 value at index 53 is 1.712109.')
y=paragraph(y,'Fig. E2. Four-tone material observability under the identical S2 commands and dwell times. All seven rows use the 1,968-edge model. The odd subspace uses antisymmetric material perturbations across the midplane. Coincident zero counts are drawn once.',9.1)+11
y=table(y,'Table I     /     Calibration sphere under layout-specific equal-echo plans',cert_header,cert_rows(src[2]),cert_width)
y=paragraph(y,'“First past cap” uses the S2 spectrum in the same assembly row. For the stronger comparison using the eliminated S2 spectrum against the known and eliminated S1 caps, the respective values are 1.712109 and 2.276017 for RWG, and 1.448463 and 1.755553 for P7.',9.2)+10
end(y,'The baseline and blind imaging use locked_plan for each layout. The geometry ablation holds the S2 plan fixed. At 3.50 GHz the S1 response on this support reaches at most 40.201% of the sphere target. This explains the S1 counts of 30 in the figure and 35 in Table I. The independent edge-element check uses Shared_RWG_A6_A7_P7.',src[2]+'.csv     /     '+src[3]+'.csv')
y=start(3,'Separation at higher detection thresholds',
'The eliminated S2 count exceeds both S1 caps at all seven thresholds in the three principal comparisons. At threshold 5, the advantage over known-assembly S1 narrows to two or three directions.')
y=paragraph(y,'Fig. E3. The eliminated S2 count minus (a) the known and (b) the eliminated S1 cap. (c) The next S2 singular value after the known S1 cap, divided by the threshold. The noise model and the schedule within each series remain fixed.',9.1)+9
z=source(src[4]);rows=[]
for t in TAUS:
    v=[one(z,case=c,tau=t) for c in ('RWG','J22','P7')]
    rows.append([f'{t:g}',*[sequence(r,'S2_eliminated','cap_kn','cap_el') for r in v]])
y=table(y,'Eliminated S2 count  /  known S1 cap  /  eliminated S1 cap',['Threshold','Baseline RWG','Fixed feed, 22 × 4','Edge FEM P7'],rows,[85,144,151,146],17.7)
rows=[]
for t in [3.,5.]:
    for c in ('RWG','J22','P7'):
        r=one(z,case=c,tau=t)
        rows.append([labels[c],int(t),sequence(r,'k_kn','k_el'),sequence(r,'margin_kn','margin_el'),f(r['sigma_cap_kn_plus1'],6),f(r['sigma_cap_el_plus1'],6)])
y=table(y,'Cuts, margins and first values past the cap     /     known and eliminated S1',
  ['Model','Threshold','Cuts','Margins','Past known','Past eliminated'],rows,[73,78,82,82,103,119],17.5)
end(y,'All 26,244 tone–state pairs were evaluated for each witness. The projector search spans dimensions 0 to 144. A separate internally balanced 22 × 4 design using different echo targets gives only 31 at threshold 5, so the separation depends on the design.',src[4]+'.csv')
y=start(4,'Observability with complex material steps',
'With sphere contrast 1.5 − j0.3, S2 retains 116 directions at unit threshold. The corresponding known and eliminated S1 caps are 103 and 95. Both backgrounds allow 1,024 real perturbation coordinates.')
y=paragraph(y,'Fig. E4. Comparison of the S2 count with two all-codebook S1 upper bounds under complex perturbations. The lossless control and lossy sphere share the original locked commands and the same 0.10 complex RMS scaling.',9.1)+11
z=source(src[5]);a=[];b=[]
for c,t in product(('C0','C03'),[1.,2.,3.]):
    v=[one(z,case=c,tau=t,assembly=m)for m in MODES]
    r=v[1];front=[r['chi_loss'],int(t)]
    a.append(front+[' / '.join(j[k]for j in v) for k in ['S2_plan','cap','S2_odd']])
    b.append(front+select(r,'real_dominant','loss_dominant')+[f(r['real_energy'],3),f(r['loss_energy'],3),sequence(r,'eliminated_margin_known','eliminated_margin_removed')])
y=table(y,'Material counts     /     known, eliminated and softened assembly',['Loss','Threshold','S2 count','S1 cap','S2 odd count'],a,[67,83,130,120,133],18.2)
y=table(y,'Eliminated S2 subspace     /     dominant coordinates and total energy',
        ['Loss','Threshold','Real-led','Loss-led','Real energy','Loss energy','Margins'],b,[61,83,54,54,95,97,83],18)
end(y,'Loss denotes the nonnegative imaginary-loss coefficient for the positive-time phasor convention. The loss tangent is 0.12 inside the lossy sphere. Dominance uses the larger squared norm of the two halves of a right singular vector. Energy sums are invariant under rotations within a fully retained cluster. Counts refer to the unconstrained local linear space.',src[5]+'.csv')
y=start(5,'Resonance crossing and the initial direction',
'At 3.50 GHz, the Target 1 directional cosine is −0.7171 for G3 and +0.9855 for S2. Only one of the 200 G3 total-wave entries rotates beyond 90°, while 124 scattered-wave changes oppose the initial tangent.')
y=paragraph(y,'Fig. E5. (a,b) Isolated pole power for representative high-dwell codes. (c) Directional cosine for all 20 codes. (d) Phase of the blank-subtracted change relative to its zero-start tangent, weighted by dwell and the two amplitudes.',8.95,step=12.6)+7
z=source(src[6]);r0=source('E5_pole_summary');rows=[]
for n,bg in product(['G3','S2'],['target1','sphere']):
    r=one(r0,layout=n,load=bg)
    rows.append([n+(' target 1' if bg=='target1' else ' sphere'),r['valid_pairs']+'/20',*[f(r[k],3)for k in ['empty_f_MHz_med','loaded_f_MHz_med','shift_MHz_med','loaded_width_MHz_med']],f(r['loaded_Q_med'],1),r['crosses_3500_count']])
y=table(y,'Paired pole medians in MHz     /     independent medians of per-code quantities',
 ['Layout','Pairs','Empty','Loaded','Shift','Width','Loaded Q','Crossings'],rows,[89,48,70,70,62,50,71,72],17.4,8.3)
rows=[]
for j in range(4):
    f0=TONES[j]
    rs=[next(r for r in z if float(r['MHz'])==f0 and r['load']=='target1'and r['layout']==n) for n in ('G3','S2')]
    rows.append([str(f0),*[' / '.join(f(r['S_phase_'+k+'_deg'],3)for k in ['med','max']) for r in rs],*[f(r['cosine'],5)for r in rs]])
y=table(y,'Target 1     /     total-wave phase rotation in degrees, median and maximum',
 ['MHz','G3 phase','S2 phase','G3 cosine','S2 cosine'],rows,[67,132,132,100,100],16.8,8.4)
end(y,'Widths are fitted pole widths. For G3 with Target 1, the sampled half-power width is 4.985 MHz. The pole model explains the sign in 19 of 20 codes, with a median relative wave error of 47.3%. This is a retrospective nominal-assembly diagnostic.',src[6]+'.csv')
book.add_metadata({'/Title':'Paper B | Figures and numerical tables','/Subject':'Local material observability in microwave cavities'})
with (HERE/'Paper_B_Gemini.pdf').open('wb') as o:book.write(o)
write('E1_echo_targets.csv',[r for r in source('echo_audit') if r['case'] in ('J18','J22')])
with zipfile.ZipFile(HERE/'Paper_B_Figures_Data.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for filename in figures:z.write(HERE/'figures'/(filename+'.pdf'),'figures/'+filename+'.pdf')
    for file in [*src,'E1_echo_targets']:z.write(DATA/(file+'.csv'),'data/'+file+'.csv')


