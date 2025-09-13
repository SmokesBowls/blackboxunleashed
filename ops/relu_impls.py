import time, numpy as np
from runtime.zw_runtime import register_op

def numpy_relu(X):
    t0=time.perf_counter(); Y=np.maximum(X,0.0); t1=time.perf_counter()
    return {"time_ms": (t1-t0)*1000.0}
register_op("relu","numpy","cpu::numpy", lambda **kw: numpy_relu(kw["X"]))

try:
    from numba import njit, prange
    @njit(parallel=True, fastmath=True)
    def _numba(X,Y):
        n=X.size
        for i in prange(n):
            v=X.flat[i]
            Y.flat[i]= v if v>0.0 else 0.0
    def numba_relu(X):
        Y = np.empty_like(X); _numba(X,Y)  # warmup
        t0=time.perf_counter(); _numba(X,Y); t1=time.perf_counter()
        return {"time_ms": (t1-t0)*1000.0}
    register_op("relu","numba","cpu::numba", lambda **kw: numba_relu(kw["X"]))
except Exception:
    pass
