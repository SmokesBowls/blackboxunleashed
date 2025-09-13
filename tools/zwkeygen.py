import os, base64, json
from pathlib import Path
from nacl import signing, public
HOME = Path.home(); KD = HOME/".zw"/"keys"; KD.mkdir(parents=True, exist_ok=True)

# Ed25519 signing (publisher)
sign_sk = signing.SigningKey.generate()
sign_pk = sign_sk.verify_key

# X25519 (device recipient)
dev_sk = public.PrivateKey.generate()
dev_pk = dev_sk.public_key

def b64(x): return base64.b64encode(bytes(x)).decode("ascii")

(Path(KD/"ed25519_sk")).write_text(b64(sign_sk))
(Path(KD/"ed25519_pk")).write_text(b64(sign_pk))
(Path(KD/"x25519_sk")).write_text(b64(dev_sk))
(Path(KD/"x25519_pk")).write_text(b64(dev_pk))

print("Wrote keys under", KD)
print("ed25519_pub:", b64(sign_pk))
print("x25519_pub :", b64(dev_pk))

# Write (or update) a trust store template (local device)
TS = Path("runtime/trust_store.json")
if not TS.exists():
    TS.parent.mkdir(parents=True, exist_ok=True)
    ts = {
      "version": 1,
      "device": {"x25519_pub": b64(dev_pk)},
      "allowed_signers": [{"name": "local-publisher", "ed25519_pub": b64(sign_pk)}]
    }
    TS.write_text(json.dumps(ts, indent=2))
    print("Wrote runtime/trust_store.json")
else:
    print("runtime/trust_store.json already exists; update allowed_signers there as needed.")
