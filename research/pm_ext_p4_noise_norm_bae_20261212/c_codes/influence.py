"""Post-seal physical tangent diagnostic, never used by the estimator."""
from common import np, RUN, HERE, json, upper, coded, METHODS, writer
from score_codes import check_closure, rms
from scipy.linalg import solve


def audit():
    check_closure()
    tags = json.loads((RUN/'offline'/'labels.json').read_text())
    with np.load(RUN/'legal'/'design.npz') as d:
        fit, held = d['gamma'], d['new_gamma']
    base, operators, rows = {}, {}, []
    for item in tags:
        name, mode, idx = item['name'], item['mode'], item['index']
        filename = f'{idx:03d}.npz'
        with np.load(RUN/'predictions'/filename) as d:
            prediction = upper(d['held'][:,METHODS.index('L2')])
        if item['k']==0:
            base[name,mode] = prediction
            continue
        with np.load(RUN/'legal'/filename) as d:
            sig = float(d['sigma'])
        with np.load(RUN/'offline'/filename) as d:
            s, delta = d['s'],upper(d['delta'])
        if name not in operators:
            chain = []
            for ss,g,h in zip(s,fit,held):
                _, J = coded(ss,g,derivative=True)
                _, K = coded(ss,h,derivative=True)
                JJ = J.conj().T@J + (sig/.06)**2*np.eye(J.shape[1])
                chain.append(K@solve(JJ,J.conj().T,assume_a='pos'))
            operators[name] = np.array(chain)
        measured = (prediction-base[name,mode]).reshape(4,-1)
        direction = (operators[name] @ delta.reshape(4,-1,1)).squeeze(-1)
        ratio = np.vdot(direction,measured).real/(np.linalg.norm(direction)*np.linalg.norm(measured))
        rows.append(dict(**item, predicted_sigma=rms(direction)/(np.sqrt(2)*sig),
                         measured_sigma=rms(measured)/(np.sqrt(2)*sig),
                         relative_residual=rms(measured-direction)/rms(measured),
                         cosine=ratio, predicted_amplification=rms(direction)/rms(delta)))
    writer(HERE/'influence.csv',rows)


if __name__=='__main__':
    audit()
