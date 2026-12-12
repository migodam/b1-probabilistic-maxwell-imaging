"""Cross-platform empty fixture precision. No targets or held design required."""
from common import *
from geometry import Geometry,selection_parameters,_modal_feed
def check():
    t=clock()
    with np.load(DATA/'legal.npz',allow_pickle=False) as f:
        coarse=f['z_empty_coarse'];fine=f['z_empty_fine'];gamma=f[KEY+'_gamma']
    h=Geometry(**selection_parameters(contract()['geometry_config']))
    feed=_modal_feed(h,1.,False)
    waves=lambda z:load(z_to_s(z)[0],ACTIVE[4],gamma)[0]
    gap=waves(feed)-waves(fine)
    rec=dict(empty_absolute=float(abs(feed-fine).max()),empty_relative=float(np.linalg.norm(feed-fine)/np.linalg.norm(fine)),
       reference_max_abs=float(abs(fine).max()),grid_difference=float(abs(coarse-fine).max()),
       rms_in_sigma=rms(upper(gap))/contract()['conditions'][KEY]['thermal_sigma'],seconds=clock()-t)
    print('EMPTY CHECK',rec,flush=True)
    write_json(HERE/'blank_precision.json',as_json(rec))
if __name__=='__main__':
    with threadpool_limits(limits=1):check()
