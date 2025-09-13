import argparse, json
from runtime.zwsec import load_bundle
from tools.zw_ir_parser import parse_zw_ir
from demo import run_graph

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", required=True)
args = ap.parse_args()

gtxt, hdr = load_bundle(args.bundle, mode="open")
print("ZW-OPEN header:", json.dumps(hdr, indent=2))
ir = parse_zw_ir(gtxt)
out = run_graph(ir)
print("done → tensors:", ", ".join(sorted(out.keys())))
