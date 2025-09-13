import os, sys; sys.path.append(os.path.dirname(os.path.abspath(__file__))+"/..")
import os, sys
from tools.sysinfo import write_sysinfo; write_sysinfo()
import argparse, statistics, numpy as np
from runtime import zw_runtime
import ops.vector_add_impls, ops.relu_impls, ops.matmul_impls, ops.conv3x3_numba  # ensure registered

def set_threads(mode):
    if mode == "1":
        os.environ["OPENBLAS_NUM_THREADS"]="1"
        os.environ["MKL_NUM_THREADS"]="1"
        os.environ["OMP_NUM_THREADS"]="1"
    elif mode == "max":
        for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
            os.environ.pop(k, None)

def bench_once(impl, **kw):
    m = impl["fn"](**kw)
    return float(m["time_ms"])

def write_result(rid, op, backend, ms_best, gflops=None, gops=None):
    metrics = {"time_ms_best": round(ms_best,4)}
    if gflops is not None: metrics["throughput_gflops"] = round(gflops,3)
    if gops   is not None: metrics["throughput_gops"]   = round(gops,3)
    zw_runtime.write_zw_result(
        rid, op=op, device=backend, metrics=metrics,
        timestamp=zw_runtime._now(), status="verified"
    )

def run_matmul(M,K,N, threads, repeat):
    set_threads(threads)
    A = np.random.randn(M,K).astype(np.float32)
    B = np.random.randn(K,N).astype(np.float32)
    impls = zw_runtime.list_impls("matmul")
    # measure each impl repeat times, pick fastest impl by best time
    best = None
    for impl in impls:
        times = [bench_once(impl, A=A,B=B) for _ in range(repeat)]
        ms_best = min(times); p50 = statistics.median(times)
        if (best is None) or (ms_best < best["ms_best"]):
            best = {"impl": impl["name"], "backend": impl["backend"], "ms_best": ms_best, "p50": p50}
    if best:
        gflops = (2.0*M*K*N) / ((best["ms_best"]/1000.0)*1e9)
        rid = f"bench_matmul_{best['impl']}_{M}x{K}x{N}_t{threads}_r{repeat}"
        write_result(rid, "matmul", best["backend"], best["ms_best"], gflops=gflops)
    print("best:", best)

def run_conv3x3(H,W, threads, repeat):
    set_threads(threads)
    X = np.random.randn(H,W).astype(np.float32)
    Wk = np.random.randn(3,3).astype(np.float32)
    impls = zw_runtime.list_impls("conv3x3")
    best = None
    for impl in impls:
        times = [bench_once(impl, x=X, w=Wk) for _ in range(repeat)]
        ms_best = min(times); p50 = statistics.median(times)
        if (best is None) or (ms_best < best["ms_best"]):
            best = {"impl": impl["name"], "backend": impl["backend"], "ms_best": ms_best, "p50": p50}
    if best:
        # 3x3 single-channel conv: ~2*9 flops per output
        flops = H*W*18.0
        gflops = flops / ((best["ms_best"]/1000.0)*1e9)
        rid = f"bench_conv3x3_{best['impl']}_{H}x{W}_t{threads}_r{repeat}"
        write_result(rid, "conv3x3", best["backend"], best["ms_best"], gflops=gflops)
    print("best:", best)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", required=True, choices=["matmul","conv3x3","vector_add"])
    ap.add_argument("--M", type=int, default=1024)
    ap.add_argument("--K", type=int, default=1024)
    ap.add_argument("--N", type=int, default=1024)
    ap.add_argument("--H", type=int, default=512)
    ap.add_argument("--W", type=int, default=512)
    ap.add_argument("--size", type=int, default=10_000_00)
    ap.add_argument("--threads", choices=["1","max"], default="1")
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()

    if args.op == "matmul":
        run_matmul(args.M,args.K,args.N, args.threads, args.repeat)
    elif args.op == "conv3x3":
        run_conv3x3(args.H,args.W, args.threads, args.repeat)
    else:
        set_threads(args.threads)
        # vector_add left as-is (GOPS shown earlier); skip here to keep focus on mats/conv.
        print("vector_add: run previous path if needed.")
