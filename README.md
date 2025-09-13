# Blackbox Unleashed

Signed + device-encrypted ML bundles with dual run modes:
- **sealed**: locked execution (ed25519-signed, x25519 sealed).
- **open**: verified + human-readable.

## Quickstart
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# generate keys and trust store (once per device)
python tools/zwkeygen.py

# pack a bundle
python tools/zwpack.py --graph graphs/graph_dense_relu.zw \
  --out bundles/dense_relu.zwb --note "demo" --ttl 86400

# run sealed / open
python demo.py --bundle bundles/dense_relu.zwb --mode sealed
python demo.py --bundle bundles/dense_relu.zwb --mode open

