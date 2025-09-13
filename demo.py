import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools.sysinfo import write_sysinfo; write_sysinfo()

import argparse, numpy as np
from tools.zw_ir_parser import parse_zw_ir
from runtime import zw_runtime
from runtime import zwsec  # bundle loader

# register ops (side-effect registration)
import ops.vector_add_impls   # noqa: F401
import ops.relu_impls         # noqa: F401
import ops.matmul_impls       # noqa: F401
import ops.conv3x3_numba      # noqa: F401
import ops.add_impls          # noqa: F401

def run_graph(ir):
    T = {}

    # materialize inputs/params
    for d in ir.get("inputs", []):
        shape = tuple(d.get("shape", [])) or (1,)
        T[d["id"]] = np.random.randn(*shape).astype(np.float32)
    for p in ir.get("params", []):
        shape = tuple(p["shape"])
        scale = 1.0 / max(1, sum(shape))
        T[p["id"]] = (np.random.randn(*shape) * scale).astype(np.float32)

    # execute ops
    for op in ir.get("ops", []):
        typ = op["type"]

        if typ == "matmul":
            A, B = T[op["a"]], T[op["b"]]
            M,K = A.shape; K2,N = B.shape
            assert K == K2, f"MatMul mismatch: {A.shape} @ {B.shape}"
            impl = zw_runtime.pick_impl("matmul", f"{M}x{K}x{N}") \
                   or {"name":"numpy","backend":"cpu::numpy","fn":lambda **kw: {"time_ms":0.0}}
            m = impl["fn"](A=A, B=B)
            T[op["out"]] = A @ B
            print(f"[matmul:{impl['name']}@{impl['backend']}] {m['time_ms']:.3f} ms")

        elif typ == "relu":
            X = T[op["x"]]
            impl = zw_runtime.pick_impl("relu", str(X.size)) \
                   or {"name":"numpy","backend":"cpu::numpy","fn":lambda **kw: {"time_ms":0.0}}
            m = impl["fn"](X=X)
            T[op["out"]] = np.maximum(X, 0.0)
            print(f"[relu:{impl['name']}@{impl['backend']}] {m['time_ms']:.3f} ms")

        elif typ == "add":
            A, B = T[op["a"]], T[op["b"]]
            impl = zw_runtime.pick_impl("add", str(A.size)) \
                   or {"name":"numpy","backend":"cpu::numpy","fn":lambda **kw: {"time_ms":0.0}}
            m = impl["fn"](a=A, b=B)
            T[op["out"]] = A + B
            print(f"[add:{impl['name']}@{impl['backend']}] {m['time_ms']:.3f} ms")

        elif typ == "conv3x3":
            X, W = T[op["x"]], T[op["w"]]
            # squeeze to 2D if NCHW [1,1,H,W]
            if X.ndim == 4 and X.shape[:2] == (1,1):
                X2 = X[0,0]; squeezed = True
            elif X.ndim == 2:
                X2 = X; squeezed = False
            else:
                raise SystemExit(f"conv3x3 expects [H,W] or [1,1,H,W], got {X.shape}")

            # kernel [3,3] or [1,1,3,3]
            W2 = W[0,0] if (W.ndim == 4 and W.shape[:2] == (1,1)) else W

            impl = zw_runtime.pick_impl("conv3x3", f"{X2.shape[0]}x{X2.shape[1]}") \
                   or {"name":"numpy","backend":"cpu::numpy","fn":lambda **kw: {"time_ms":0.0}}
            m = impl["fn"](x=X, w=W)  # impl handles shapes internally

            # reference pipeline output
            Xp = np.pad(X2, ((1,1),(1,1)))
            Y2 = np.zeros_like(X2)
            for yy in range(X2.shape[0]):
                for xx in range(X2.shape[1]):
                    Y2[yy,xx] = (Xp[yy:yy+3, xx:xx+3] * W2).sum()
            T[op["out"]] = Y2[None,None,:,:] if squeezed else Y2
            print(f"[conv3x3:{impl['name']}@{impl['backend']}] {m['time_ms']:.3f} ms")

        else:
            raise SystemExit(f"Unknown op type: {typ}")

    return T

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", help="ZW-IR JSON graph file")
    ap.add_argument("--bundle", help="Sealed bundle (.zwb)")
    ap.add_argument("--mode", choices=["sealed","open"], default="sealed", help="Bundle mode")
    args = ap.parse_args()

    if args.bundle:
        gtxt, hdr = zwsec.load_bundle(args.bundle, mode=args.mode)
        if args.mode == "open" and hdr:
            print("ZW-OPEN header:", hdr)
        ir = parse_zw_ir(gtxt)
    else:
        gpath = args.graph or "graphs/graph_dense_relu.zw"
        ir = parse_zw_ir(open(gpath, "r", encoding="utf-8").read())

    out = run_graph(ir)
    print("done → tensors:", ", ".join(sorted(out.keys())))
