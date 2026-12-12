"""Assemble L only after the independent bare-array batch is closed."""
from run import forecast,threadpool_limits
if __name__=='__main__':
    with threadpool_limits(limits=1):forecast()
