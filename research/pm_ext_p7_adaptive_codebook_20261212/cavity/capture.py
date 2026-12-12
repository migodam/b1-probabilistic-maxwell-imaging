"""Synthetic instrument. Training policy receives only waves it requests, in acquisition order."""
from core import *

def instrument(work):
    secret = read(work/'instrument.npz')
    codes = read(work/'public.npz')['codes']

    def start(i, thermal):
        cursor = 0
        def acquire(indices):
            nonlocal cursor
            gamma = hardware_loads(codes[indices], ron=2,loss=1,tolerance=secret['tol'][i])
            base = load(secret['S'][i],ACTIVE4,gamma)[0]
            y = base + thermal*secret['noise'][i,cursor:cursor+len(indices)]
            cursor += len(indices)
            return y
        return acquire
    return start
