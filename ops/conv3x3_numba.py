import time, numpy as np
from runtime.zw_runtime import register_op

def _ensure_hw(X):
    """Return a 2D [H,W] view. Accept [H,W] or [1,1,H,W]."""
    if X.ndim == 2:
        return X
    if X.ndim == 4 and X.shape[0] == 1 and X.shape[1] == 1:
        return X[0, 0]
    raise ValueError(f"conv3x3 expects [H,W] or [1,1,H,W], got {X.shape}")

def _ensure_k33(K):
    """Return a 3x3 kernel view. Accept [3,3] or [1,1,3,3]."""
    if K.ndim == 2 and K.shape == (3,3):
        return K
    if K.ndim == 4 and K.shape[:2] == (1,1) and K.shape[2:] == (3,3):
        return K[0,0]
    raise ValueError(f"conv3x3 kernel must be 3x3 (or 1x1x3x3), got {K.shape}")

def _pad_same(img):
    H,W = img.shape
    out = np.zeros((H+2, W+2), dtype=img.dtype)
    out[1:-1,1:-1] = img
    return out

def numpy_conv3x3(X, K):
    X2 = _ensure_hw(X)
    K2 = _ensure_k33(K)
    Xp = _pad_same(X2)
    H,W = X2.shape
    Y = np.zeros_like(X2)
    t0=time.perf_counter()
    for y in range(H):
        for x in range(W):
            s  = Xp[y  ,x  ]*K2[0,0] + Xp[y  ,x+1]*K2[0,1] + Xp[y  ,x+2]*K2[0,2]
            s += Xp[y+1,x  ]*K2[1,0] + Xp[y+1,x+1]*K2[1,1] + Xp[y+1,x+2]*K2[1,2]
            s += Xp[y+2,x  ]*K2[2,0] + Xp[y+2,x+1]*K2[2,1] + Xp[y+2,x+2]*K2[2,2]
            Y[y,x] = s
    t1=time.perf_counter()
    return {"time_ms": (t1-t0)*1000.0}

# Always register a NumPy path
register_op("conv3x3","numpy","cpu::numpy",
            lambda **kw: numpy_conv3x3(kw["x"], kw["w"]))

# Optional: Numba accelerated path
try:
    from numba import njit, prange

    @njit(parallel=True, fastmath=True)
    def _numba_conv3x3(Xp, K, Y):
        H, W = Y.shape
        for y in prange(H):
            for x in range(W):
                s  = Xp[y  ,x  ]*K[0,0] + Xp[y  ,x+1]*K[0,1] + Xp[y  ,x+2]*K[0,2]
                s += Xp[y+1,x  ]*K[1,0] + Xp[y+1,x+1]*K[1,1] + Xp[y+1,x+2]*K[1,2]
                s += Xp[y+2,x  ]*K[2,0] + Xp[y+2,x+1]*K[2,1] + Xp[y+2,x+2]*K[2,2]
                Y[y,x] = s

    def numba_conv3x3(X, K):
        X2 = _ensure_hw(X)
        K2 = _ensure_k33(K)
        Xp = _pad_same(X2)
        Y = np.zeros_like(X2)
        _numba_conv3x3(Xp, K2, Y)  # warmup
        t0=time.perf_counter(); _numba_conv3x3(Xp, K2, Y); t1=time.perf_counter()
        return {"time_ms": (t1-t0)*1000.0}

    register_op("conv3x3","numba","cpu::numba",
                lambda **kw: numba_conv3x3(kw["x"], kw["w"]))
except Exception:
    # If numba isn't available, we still have the numpy impl
    pass
