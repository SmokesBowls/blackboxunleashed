import time, numpy as np
from runtime.zw_runtime import register_op

# NumPy baseline
def numpy_add(a, b):
    t0 = time.perf_counter(); _ = a + b; t1 = time.perf_counter()
    return {"time_ms": (t1 - t0) * 1000.0}

register_op("add", "numpy", "cpu::numpy", lambda **kw: numpy_add(kw["a"], kw["b"]))

# Optional: Numba accelerated
try:
    from numba import njit, prange

    @njit(parallel=True, fastmath=True)
    def _numba_add(a, b, c):
        n = c.size
        for i in prange(n):
            c.flat[i] = a.flat[i] + b.flat[i]

    def numba_add(a, b):
        c = np.empty_like(a, dtype=np.result_type(a, b))
        _numba_add(a, b, c)  # warmup
        t0 = time.perf_counter(); _numba_add(a, b, c); t1 = time.perf_counter()
        return {"time_ms": (t1 - t0) * 1000.0}

    register_op("add", "numba", "cpu::numba", lambda **kw: numba_add(kw["a"], kw["b"]))
except Exception:
    # no numba available; numpy path still works
    pass
