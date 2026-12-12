"""Timing probe on the fixed auxiliary development specimen, independent of all six objects."""
from core import *
import design

def run():
    contract = {'geometry':'closed_modal', 'geometry_config':json.loads((BASE/'config_closed_modal_dual.json').read_text())}
    model = make_model('closed_modal',geometry_config=contract['geometry_config'])
    m = EmptyCalibratedModel(model,np.zeros((12,12)))
    xdev = design.material(model, -1)
    P0 = prior(m)
    s, ds = z_to_s(*m.forward(xdev,jac=True))
    gamma = hardware_loads(candidate_codes([]), ron=2, loss=1)
    y = load(s, ACTIVE4, gamma[:20])[0]
    J = transfer_jac(s, ds, gamma[:20])
    from network import upper_jac
    J0 = upper_jac(load(s, ACTIVE4, gamma[:20],ds)[1])
    err = np.linalg.norm(J - np.concatenate((J0.real,J0.imag),axis=1))/np.linalg.norm(J)
    assert err < 1e-10
    print('reference partials',err,flush=True)
    times = []
    for c in [8,12,16,20]*3:
        _, _, cost = step(m,P0,gamma,list(range(c)),y[:c],.00026,.12)
        print(cost['obs'],np.round([cost[k] for k in ['fit_s','jac_all_s','greedy_s','wall_s']],4),flush=True)
        times.append(cost)
    return {'tangent_error':err,'times':times}
if __name__ == '__main__':
    print(json.dumps(run()))
