"""Static placement, conductor-only OpenSCAD preview and exact controller tables."""
import csv,numpy as np,json
import hardware as h,design as d,split,acquire
H=d.ROOT/'hardware'
scale=299792458/3.e6
def fields(tag,a):
    return {tag+x:y for x,y in zip('xyz',a)}
def cad_string(z):
    return '['+', '.join(f'{x:.8f}' for x in z)+']'
def engineering():
    H.mkdir(exist_ok=True);rows=[];cmds=[]
    for arm in ['S1','S2']:
        g=acquire.geo(arm)
        sc=['// Dimensions in mm. Optional visual feed gap. The MoM model uses gap=0.',
            'gap=0.20;','stock=0.05;','show_box=true;',
            'module strip(){ for(dir=[-1,1]) translate([dir*('+str(.3*scale)+'+gap)/4,0,0]) cube([('+str(.3*scale)+'-gap)/2,'+str(.024*scale)+',stock],center=true); }']
        for i,(r,v,w) in enumerate(zip(*d.stations(g))):
            a=r*scale
            rows.append(dict(metal=arm,port=i,role='fixed drive' if i in d.active else ('option' if i in h.SIDE else 'passive'),
                **fields('center_mm_',a),**fields('direction_',v),**fields('width_',w),**fields('tipP_mm_',a+.15*scale*v),**fields('tipN_mm_',a-.15*scale*v)))
            A=np.vstack([np.c_[v,w,np.cross(v,w),a],[0,0,0,1]])
            color=('Tomato' if i in d.active else ('Teal' if i in h.SIDE else 'Goldenrod'))
            sc.append(f'// port {i}\ncolor("{color}") multmatrix(['+', '.join(cad_string(a) for a in A)+']) strip();')
        W=d.DIMS/2*scale
        points=[[x,y,z] for z in [-W[2],W[2]] for x,y in [(-W[0],-W[1]),(W[0],-W[1]),(W[0],W[1]),(-W[0],W[1])]]+[[0,0,W[2]+scale*g.get('roof',0)]]
        faces=[[0,1,2,3]]+[[k,k+4,4+(k+1)%4,(k+1)%4] for k in range(4)]+[[4+k,8,4+(k+1)%4] for k in range(4)]
        sc.extend(['// Translucent solid denotes the volume inside the walls.',
            'if(show_box) color([0.15,0.27,0.40,0.12]) polyhedron(points=['+','.join(map(cad_string,points))+'],faces='+str(faces)+',convexity=8);'])
        (H/(arm+'.scad')).write_text('\n'.join(sc)+'\n')
        d.table(H/(arm+'_inside_mm.csv'),[dict(vertex=i,**fields('',p)) for i,p in enumerate(points)])
    d.table(H/'ports.csv',rows)
    parts=[]
    for circuit in ['main','split']:
        for f in h.FS:
            for Q in [30,50,80]:
                b=h.components(f,Q) if circuit=='main' else split.parts(f,Q)[1]
                x=0j if circuit=='main' else split.parts(f,Q)[0]
                for n,a in enumerate(b):
                    parts.append(dict(model=circuit,GHz=f,Q=Q,state=n,branch_nH=([4.7,8.2,10.] if circuit=='main' else [0,3.3,3.9])[n],R_ohm=a.real,X_ohm=a.imag,common_R=x.real,common_X=x.imag))
            for arm in ('S1','S2','S3'):
                dic=json.loads((d.DATA/('plans.json' if circuit=='main' else 'split_plans.json')).read_text())[arm][str(f)]
                for j,(c,r,w) in enumerate(zip(dic['codes'],dic['route'],dic['weights'])):
                    cons=dict(model=circuit,arm=arm,GHz=f,slot=j+1,mask=r,dwell=w)
                    states=np.empty(12,int)
                    states[h.OTHERS[r]]=c;states[h.ROUTES[r]]=2 if f<3.01 else (1 if f<3.4 else 0)
                    cons.update({'src'+str(k):v for k,v in enumerate(h.ROUTES[r])})
                    cons.update({'P'+str(k):v for k,v in enumerate(states)})
                    cmds.append(cons)
    d.table(H/'commands.csv',cmds);d.table(H/'branches.csv',parts)
if __name__=='__main__':engineering()
