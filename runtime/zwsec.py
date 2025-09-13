import json, base64, hashlib, time
from pathlib import Path
from nacl import signing, public
import os
SEALED_ONLY = os.environ.get('ZW_SEALED_ONLY','0')=='1'

def b64d(s): return base64.b64decode(s.encode("ascii"))
def canon(d): return json.dumps(d, separators=(",",":"), sort_keys=True).encode()

_REPLAY_DB = Path("runtime/replay_db.json")

def _seen_nonce(nonce_b64: str, enforce: bool):
    if not nonce_b64:
        return
    db = {"seen": {}}
    if _REPLAY_DB.exists():
        try:
            db = json.loads(_REPLAY_DB.read_text())
        except Exception:
            db = {"seen": {}}
    if nonce_b64 in db.get("seen", {}):
        if enforce:
            raise SystemExit("ZWSEC: replayed bundle (nonce seen)")
    db.setdefault("seen", {})[nonce_b64] = int(time.time())
    _REPLAY_DB.parent.mkdir(parents=True, exist_ok=True)
    _REPLAY_DB.write_text(json.dumps(db, indent=2))

def load_bundle(path: str, mode: str = "sealed"):
    b = json.loads(Path(path).read_text())
    header_full = b["header"]
    hdr = dict(header_full)
    hdr_sig_b64 = hdr.pop("header_sig_b64", None)
    if not hdr_sig_b64:
        raise SystemExit("ZWSEC: missing header_sig_b64")
    hdr_sig = base64.b64decode(hdr_sig_b64)
    ct = b64d(b["ciphertext_b64"])

    # trust store
    ts = json.loads(Path("runtime/trust_store.json").read_text())
    allowed = {e["ed25519_pub"] for e in ts.get("allowed_signers", [])}
    revoked_signers = set(ts.get("revoked_signers", []))
    revoked_hashes  = set(ts.get("revoked_bundles_sha256", []))
    replay_enforce  = bool(ts.get("replay", {}).get("enforce", False))

    signer = hdr.get("signer_ed25519_pub")
    if signer in revoked_signers:
        raise SystemExit("ZWSEC: signer revoked")
    if allowed and signer not in allowed:
        raise SystemExit("ZWSEC: signer not in trust store")

    # verify signed header
    vk = signing.VerifyKey(base64.b64decode(signer))
    vk.verify(canon(hdr), hdr_sig)

    # expiry
    if int(time.time()) > int(hdr["exp"]):
        raise SystemExit("ZWSEC: bundle expired")

    # anti-replay (nonce is in signed header)
    _seen_nonce(hdr.get("nonce_b64",""), replay_enforce)

    # decrypt payload
    dev_sk_b64 = (Path.home()/".zw"/"keys"/"x25519_sk").read_text().strip()
    dev_sk = public.PrivateKey(b64d(dev_sk_b64))
    pt = public.SealedBox(dev_sk).decrypt(ct)

    # split payload, bind to header via hash
    pay_sig, payload = pt[:64], pt[64:]
    sha = hashlib.sha256(payload).hexdigest()
    if sha != hdr["content_sha256"]:
        raise SystemExit("ZWSEC: content hash mismatch")
    if sha in revoked_hashes:
        raise SystemExit("ZWSEC: bundle revoked")

    # verify payload signature
    vk.verify(payload, pay_sig)

    graph_text = payload.decode("utf-8")
    return (graph_text, header_full) if mode == "open" else (graph_text, None)
