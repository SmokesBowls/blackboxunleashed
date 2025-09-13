import time, numpy as np
from runtime.zw_runtime import register_op

def numpy_vecadd(A,B):
    t0=time.perf_counter(); C=A+B; t1=time.perf_counter()
    return {"time_ms": (t1-t0)*1000.0}
register_op("vector_add","numpy","cpu::numpy", lambda **kw: numpy_vecadd(kw["A"], kw["B"]))

try:
    from numba import njit, prange
    @njit(parallel=True, fastmath=True)
    def _numba(A,B,C):
        n=A.shape[0]
        for i in prange(n):
            C[i]=A[i]+B[i]
    def numba_vecadd(A,B):
        C=np.empty_like(A); _numba(A,B,C)  # warmup
        t0=time.perf_counter(); _numba(A,B,C); t1=time.perf_counter()
        return {"time_ms": (t1-t0)*1000.0}
    register_op("vector_add","numba","cpu::numba", lambda **kw: numba_vecadd(kw["A"], kw["B"]))
except Exception:
    pass
