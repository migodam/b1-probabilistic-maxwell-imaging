"""Self-contained same-scale volume explorer. 32-bit display values, no fitting."""
import zlib,base64,json
from b_plates import ready,load_case,loc,CASES,HERE,FREQ,lift,np
from score_extra import project
def frame(eps,theta):
    return np.concatenate([eps.real,eps.imag,theta],axis=0)
def packed(x):
    b=np.ascontiguousarray(x,dtype='<f4').tobytes()
    return base64.b64encode(zlib.compress(b,6)).decode('ascii')
def generate():
    ready()
    data={}
    for key in CASES:
        v,solutions=load_case(key)
        sets=[frame(v[f'eps{n}'],v[f'theta{n}']) for n in (32,16)]
        for j,z in enumerate(solutions):
            e=z['eps']
            if j<2:
                x=frame(e,lift(e,'two')[0])
                sets.append(np.concatenate([x,lift(e,'fixed')[0],project(e)[0]]))
            else:sets.append(frame(e,z['theta']))
        data[key]={'arrays':[packed(x) for x in sets],'xyz':loc(v)}
    html=(HERE/'viewer.template').read_text()
    doc=html.replace('P8_ARRAYS',json.dumps(dict(freq=FREQ,sets=data),separators=(',',':')))
    (HERE/'viewer.html').write_text(doc)
    print('Viewer bytes',len(doc.encode()))
if __name__=='__main__':generate()
