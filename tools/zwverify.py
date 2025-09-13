import os, json, base64, hashlib, argparse
from pathlib import Path
from nacl import signing, public
def b64d(s): return base64.b64decode(s.encode("ascii"))
def verify(bundle_path, print_graph=False):
    b = json.loads(Path(bundle_path).read_text())
    hdr = b["header"]; ct = b64d(b["ciphertext_b64"])
    dev_sk = public.PrivateKey(b64d((Path.home()/".zw"/"keys"/"x25519_sk").read_text().strip()))
    pt = public.SealedBox(dev_sk).decrypt(ct)
    sig, payload = pt[:64], pt[64:]
    sha = hashlib.sha256(payload).hexdigest()
    assert sha == hdr["content_sha256"], "content hash mismatch"
    vk = signing.VerifyKey(base64.b64decode(hdr["signer_ed25519_pub"]))
    vk.verify(payload, sig)
    print("Bundle OK"); print(json.dumps({"header": hdr, "payload_len": len(payload)}, indent=2))
    if print_graph: print("\n--- GRAPH ---\n" + payload.decode("utf-8"))
if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--bundle",required=True); ap.add_argument("--print-graph",action="store_true")
    a=ap.parse_args(); verify(a.bundle, a.print_graph)
