"""Exercise the read-only curvature adapter with independent synthetic inputs."""
from engine import OUT,HERE,np,write_json,threadpool_limits
from implicit import torch,ImplicitPrior
from importlib.util import spec_from_file_location,module_from_spec
import warnings

def compare():
    spec=spec_from_file_location('implicit_frozen',OUT/'implicit_frozen.py')
    mod=module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.set_num_threads(1)
    rng=np.random.default_rng(20261212)
    x=rng.uniform(0.,2.,216)
    diag=np.diag(np.diag(rng.uniform(.1,1.,216)))
    diag.flags.writeable=False
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        a=mod.ImplicitPrior(6,4.).prox(x,diag)
    with warnings.catch_warnings(record=True) as now:
        warnings.simplefilter('always')
        b=ImplicitPrior(6,4.).prox(x,diag)
    assert np.array_equal(a,b)
    result=dict(matching_elements=int(np.sum(a==b)),max_abs=float(np.abs(a-b).max()),
        warning_before=len(seen),warning_after=len(now))
    print(result)
    write_json(HERE/'copy_test.json',result)
if __name__=='__main__':
    with threadpool_limits(limits=1):compare()
