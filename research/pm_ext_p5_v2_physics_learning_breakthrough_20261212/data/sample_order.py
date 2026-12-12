"""Frozen seed groups, family order and streaming priorities."""
FAMILIES = ('polytope','shell','eccentric','columns','graded')
COUNTS = dict(train=200, val=25, ood=5)
BASE = dict(train=250612000, val=250622000, ood=250632000)


def stream():
    yield from (('val',i) for i in range(5))
    for i in range(200):
        yield 'train',i
        if (i + 1) in (20,50,80,110):
            k = (i+1-20)//30
            yield from (('val',j) for j in range(5+5*k,10+5*k))
    yield from (('ood',i) for i in range(5))
