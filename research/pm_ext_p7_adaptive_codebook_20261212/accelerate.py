"""Same open-grid estimator, using an optimized convolution on Apple Silicon."""
import os
if os.environ.get('P7_SIMD','0')=='1':
    from simd import activate
    activate()
