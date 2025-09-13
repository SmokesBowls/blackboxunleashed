import os, json, base64, time, hashlib, argparse
from pathlib import Path
from nacl import signing, public

def b64e(b): return base64.b64encode(b).decode("ascii")
def b64d(s): return base64.b64decode(s.encode("ascii"))
def canon(d): return json.dumps(d, separators=(",",":"), sort_keys=True).encode()

def load_key(p): return b64d(Path(p).read_text().strip())

def pack(graph_path, out_path, note=None, ttl_sec=86400):
    gtxt = Path(graph_path).read_text(encoding="utf-8")
    payload = gtxt.encode("utf-8")
    csum = hashlib.sha256(payload).hexdigest()

    kd = Path.home()/".zw"/"keys"
    sk = signing.SigningKey(load_key(kd/"ed25519_sk"))
    pk_b64 = Path(kd/"ed25519_pk").read_text().strip()

    # signed header (claims)
    ts = json.loads(Path("runtime/trust_store.json").read_text())
    recip_b64 = ts["device"]["x25519_pub"]
    now = int(time.time())
    hdr = {
      "version": 1,
      "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
      "alg": {"sign":"ed25519","seal":"x25519-sealedbox"},
      "signer_ed25519_pub": pk_b64,
      "recipient_x25519_pub": recip_b64,
      "content_sha256": csum,
      "exp": now + int(ttl_sec),
      "nonce_b64": b64e(os.urandom(16)),
      "note": note or ""
    }
    hdr_sig = sk.sign(canon(hdr)).signature
    hdr["header_sig_b64"] = b64e(hdr_sig)

    # sign + encrypt payload
    pay_sig = sk.sign(payload).signature
    sealed = public.SealedBox(public.PublicKey(b64d(recip_b64))).encrypt(pay_sig + payload)

    bundle = {"header": hdr, "ciphertext_b64": b64e(sealed)}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(bundle, indent=2))
    print("Wrote bundle:", out_path)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--ttl", type=int, default=86400)
    a=ap.parse_args()
    pack(a.graph, a.out, a.note, a.ttl)
