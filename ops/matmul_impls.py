import time, numpy as np
from runtime.zw_runtime import register_op

# --- NumPy (BLAS-backed) ---
def numpy_matmul(A,B):
    t0=time.perf_counter(); C=A@B; t1=time.perf_counter()
    return {"time_ms": (t1-t0)*1000.0}
register_op("matmul","numpy","cpu::numpy", lambda **kw: numpy_matmul(kw["A"], kw["B"]))

# --- Numba (tiled, prange step=1 only) ---
try:
    from numba import njit, prange
    BM, BN, BK = 64, 64, 32  # tweak per CPU

    @njit(parallel=True, fastmath=True)
    def _numba_tiled(A,B,C):
        M, K = A.shape
        N = B.shape[1]
        for ii in range(0, M, BM):            # normal range (tile rows)
            i_max = min(ii+BM, M)
            for jj in range(0, N, BN):        # normal range (tile cols)
                j_max = min(jj+BN, N)
                # parallelize across rows INSIDE the tile with step=1 (allowed)
                for i in prange(ii, i_max):
                    for kk in range(0, K, BK):     # normal range (tile K)
                        k_max = min(kk+BK, K)
                        for k in range(kk, k_max):
                            aik = A[i, k]
                            for j in range(jj, j_max):
                                C[i, j] += aik * B[k, j]

    def numba_matmul(A,B):
        C = np.zeros((A.shape[0], B.shape[1]), dtype=A.dtype)
        _numba_tiled(A,B,C)  # warmup
        t0=time.perf_counter(); _numba_tiled(A,B,C); t1=time.perf_counter()
        return {"time_ms": (t1-t0)*1000.0}

    register_op("matmul","numba","cpu::numba",
                lambda **kw: numba_matmul(kw["A"], kw["B"]))
except Exception:
    # no numba → keep numpy-only backend
    pass
