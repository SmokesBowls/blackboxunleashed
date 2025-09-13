import time, json, os, datetime
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_PATH = RESULTS_DIR / "zw_cache.json"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

REGISTRY = {}  # { "op": [ {"name": "...","backend":"...","fn": callable}, ... ] }

def register_op(op_name, impl_name, backend, fn):
    REGISTRY.setdefault(op_name, []).append({"name": impl_name, "backend": backend, "fn": fn})

def list_impls(op_name):
    return REGISTRY.get(op_name, [])

def _now():
    return datetime.datetime.utcnow().replace(microsecond=0).isoformat() + "Z"

def write_zw_result(rid, **fields):
    lines = [f'ZW-BENCH-RESULT id="{rid}"']
    for k, v in fields.items():
        if isinstance(v, dict):
            import json as _json
            lines.append(f'{k}={_json.dumps(v, separators=(",",":"))}')
        else:
            lines.append(f'{k}="{v}"')
    out = RESULTS_DIR / f"{rid}.zw"
    out.write_text("\n".join(lines) + "\n")
    return out

def load_cache():
    if CACHE_PATH.exists():
        try: return json.loads(CACHE_PATH.read_text())
        except Exception: return {}
    return {}

def save_cache(d):
    CACHE_PATH.write_text(json.dumps(d, indent=2))

def pick_impl(op_name, shape_key):
    cache = load_cache()
    hit = cache.get(op_name, {}).get(shape_key)
    if hit:
        for impl in REGISTRY.get(op_name, []):
            if impl["name"] == hit["impl"]:
                return impl
    # fallback preference
    prefs = ["triton","numba","numpy"]
    impls = REGISTRY.get(op_name, [])
    impls_sorted = sorted(impls, key=lambda r: prefs.index(r["name"]) if r["name"] in prefs else 999)
    return impls_sorted[0] if impls_sorted else None

def autotune(op_name, shape_key, candidates, runner):
    best = None
    for impl in candidates:
        try:
            m = runner(impl)
            if best is None or m["time_ms"] < best["time_ms"]:
                best = {"impl": impl["name"], "backend": impl["backend"], "time_ms": m["time_ms"]}
        except Exception:
            pass
    if best:
        c = load_cache()
        c.setdefault(op_name, {})[shape_key] = {"impl": best["impl"], "backend": best["backend"], "metrics": {"time_ms": round(best["time_ms"],4)}}
        save_cache(c)
    return best
