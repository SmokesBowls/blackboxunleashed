# Blackbox Unleashed — Open by design. Sealed by choice.

You’ve got a dual-mode ML runtime that ships **sealed** (cryptographically protected) and audits **open** (transparent + verifiable). Same artifacts, two trust modes.

- **Sealed**: Ed25519-**signed** header → X25519 **device-encrypted** payload, with **expiry**, **nonce**, **revocation lists**, and optional **anti-replay**.  
- **Open**: verifies everything and **prints the header/graph** so researchers, auditors, and educators can see exactly what’s running.

---

## Why Open ML Models Matter

**Anyone who values transparency, trust, and creative freedom benefits from an open ML model — researchers, builders, auditors, educators, and end-users alike.**

### Researchers & Developers
- **Audit everything** — architecture, math, data pipelines, evals — to surface bias and bugs.  
- **Fork & extend** — adapt to new domains/hardware without waiting on vendors.  
- **Integrate cleanly** — open formats/APIs (ONNX, ZW-IR, PyTorch).  
- **Benchmark & tune** — honest visibility for speed/accuracy/memory tradeoffs.

### Security, Auditing & Trust
- **Independent verification** of weights/ops to catch leaks, malware, or backdoors.  
- **Provenance & policy checks** for regulated environments; no “trust the vendor” roulette.

### Educators & Students
- **Explain every layer/op** and reproduce results without NDAs or closed blobs.

### End-Users & Communities
- **Privacy** (know what’s processed, where it goes), **Customization** (local fine-tunes),  
  **Faster fixes** (community patches).

**TL;DR:** Open = trustworthy, fixable, composable. Closed = fragile black box.  
**Blackbox Unleashed** gives you both worlds: *open by design, sealed by choice.*

---

## Project Layout


fair. let’s ditch heredocs. two dead-simple ways:

## Option A (most copy-paste friendly): use `nano`, paste text, save

```bash
cd ~/zw-ecosystem-skeleton
nano README.md
```

Now **paste everything between the lines** below, then press `Ctrl+O`, `Enter`, `Ctrl+X`.

—–8<——— PASTE START ———8<—–

# Blackbox Unleashed — Open by design. Sealed by choice.

You’ve got a dual-mode ML runtime that ships **sealed** (cryptographically protected) and audits **open** (transparent + verifiable). Same artifacts, two trust modes.

* **Sealed**: Ed25519-**signed** header → X25519 **device-encrypted** payload, with **expiry**, **nonce**, **revocation lists**, and optional **anti-replay**.
* **Open**: verifies everything and **prints the header/graph** so researchers, auditors, and educators can see exactly what’s running.

---

## Why Open ML Models Matter

**Anyone who values transparency, trust, and creative freedom benefits from an open ML model — researchers, builders, auditors, educators, and end-users alike.**

### Researchers & Developers

* **Audit everything** — architecture, math, data pipelines, evals — to surface bias and bugs.
* **Fork & extend** — adapt to new domains/hardware without waiting on vendors.
* **Integrate cleanly** — open formats/APIs (ONNX, ZW-IR, PyTorch).
* **Benchmark & tune** — honest visibility for speed/accuracy/memory tradeoffs.

### Security, Auditing & Trust

* **Independent verification** of weights/ops to catch leaks, malware, or backdoors.
* **Provenance & policy checks** for regulated environments; no “trust the vendor” roulette.

### Educators & Students

* **Explain every layer/op** and reproduce results without NDAs or closed blobs.

### End-Users & Communities

* **Privacy** (know what’s processed, where it goes), **Customization** (local fine-tunes),
  **Faster fixes** (community patches).

**TL;DR:** Open = trustworthy, fixable, composable. Closed = fragile black box.
**Blackbox Unleashed** gives you both worlds: *open by design, sealed by choice.*

---

## Project Layout

```
bundles/          # sealed .zwb artifacts (signed + device-encrypted)
graphs/           # sample ZW-IR and ONNX toy graphs
ops/              # op implementations (NumPy, Numba, Triton if available)
runtime/          # zw_runtime + zwsec (verification/decryption/policy)
tools/            # keygen, pack, verify, revoke, importer, benchmarks
results/          # leaderboard & bench outputs
demo.py           # CLI runner: --graph or --bundle + --mode [sealed|open]
```

---

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Generate keys & trust (once per device):**

```bash
python tools/zwkeygen.py
```

**Pack a sealed bundle (24h TTL):**

```bash
python tools/zwpack.py --graph graphs/graph_dense_relu.zw \
  --out bundles/dense_relu.zwb --note "demo" --ttl 86400
```

**Run it:**

```bash
# locked run
python demo.py --bundle bundles/dense_relu.zwb --mode sealed

# glass-box run (prints verified header, then executes)
python demo.py --bundle bundles/dense_relu.zwb --mode open
```

**Plain graph run (no sealing):**

```bash
python demo.py --graph graphs/graph_dense_relu.zw
```

---

## Security Model (Sealed Mode)

* **Header** (JSON) is **Ed25519-signed**: tamper → fail.
* **Payload** (graph text + signature) is **X25519 sealed** to your device key.
* **Expiry (`exp`)** and **`nonce_b64`** embedded & checked (optional anti-replay DB).
* **Revocation lists**: block compromised **signers** or specific **bundle hashes**.
* **Optional policy gate**: allow-listed ops only.

**Trust store:** `runtime/trust_store.json`

* `device.x25519_pub` — who can decrypt.
* `allowed_signers` — who can publish.
* `revoked_signers` / `revoked_bundles_sha256` — deny-lists.
* `replay.enforce` — turn anti-replay on/off.

---

## Revocation & Anti-Replay (1-minute demo)

```bash
# show current trust
python tools/zwrevoke.py --list

# revoke a bundle by content hash (from open-mode header)
python tools/zwrevoke.py --bundle-hash <SHA256>

# enable anti-replay and clear DB
python tools/zwrevoke.py --replay-enforce on --clear-replay

# first sealed run (records nonce) → OK
python demo.py --bundle bundles/dense_relu.zwb --mode sealed

# second sealed run of same bundle → fails
# ZWSEC: replayed bundle (nonce seen)
python demo.py --bundle bundles/dense_relu.zwb --mode sealed
```

**Un-revoke or new bundle:**

```bash
python tools/zwrevoke.py --unrevoke-bundle <SHA256> --clear-replay
# or repack:
python tools/zwpack.py --graph graphs/graph_dense_relu.zw --out bundles/dense_relu_v2.zwb --note "v2" --ttl 86400
```

---

## GPU Acceleration (Optional, Triton)

If CUDA is available, Triton kernels auto-register:

* `ops/matmul_triton.py` — tiled matmul (masked, CUDA event timing)
* `ops/vector_add_triton.py` — vector add (masked)

Install & run:

```bash
pip install torch triton
python tools/autotune.py --op matmul --M 1024 --K 1024 --N 1024
python tools/leaderboard.py && column -t -s '|' results/leaderboard.md | head
```

---

## Benchmarks & Leaderboard

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python tools/sweep.py
python tools/leaderboard.py && column -t -s '|' results/leaderboard.md | head -n 20
```

---

## Open vs Closed vs Sealed-Open

| Mode                   | What you get                                   | When to use it                                  |
| ---------------------- | ---------------------------------------------- | ----------------------------------------------- |
| **Open**               | Full visibility (arch + weights + code)        | Research, education, audits, community builds   |
| **Closed**             | Opaque blob, vendor-controlled                 | Legacy stacks (least flexible/trustworthy)      |
| **Sealed-Open (this)** | Open design **plus** sealed execution & audits | Ship safely, audit transparently, same artifact |

> **Open by design. Sealed by choice.**
> Ship sealed for control; flip to open when you need eyes on the internals.

---

## Hygiene

* Never commit device keys: `~/.zw/keys/*`
* Ignore locals:

```
.venv/
__pycache__/
*.pyc
results/
bundles/
runtime/replay_db.json
```

If Python acts haunted:

```bash
find . -name "__pycache__" -type d -exec rm -rf {} +
```

---

## Contributing

PRs welcome for:

* New kernels (Numba/Triton), new ops, policy gates.
* Importers/exporters (ONNX/ZW-IR tools).
* Security improvements (attestation, signed release flows).

---

## License

MIT (suggested). Add your preferred license if different.
—–8<———  PASTE END  ———8<—–

Then:

```bash
git add README.md
git commit -m "README: open by design, sealed by choice"
git push -u origin main
```

---

## Option B: one-shot Python writer (no editor, no heredoc)

```bash
cd ~/zw-ecosystem-skeleton
python3 - <<'PY'
txt = r"""<PASTE THE SAME README TEXT FROM ABOVE HERE>"""
open("README.md","w",encoding="utf-8").write(txt)
print("README.md written.")
PY
```

Pick whichever feels calmer. If you want, I can also chunk the README into 3 tiny paste blocks to avoid long scrolls.
