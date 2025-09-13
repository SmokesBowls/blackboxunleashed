import json, argparse, os
from pathlib import Path

TS = Path("runtime/trust_store.json")
REPLAY_DB = Path("runtime/replay_db.json")

def load_ts():
    d = json.loads(TS.read_text())
    d.setdefault("revoked_bundles_sha256", [])
    d.setdefault("revoked_signers", [])
    d.setdefault("replay", {"enforce": False})
    return d

ap = argparse.ArgumentParser(description="Update/show ZW trust store")
ap.add_argument("--bundle-hash", help="Add a bundle hash to revocation list")
ap.add_argument("--unrevoke-bundle", help="Remove a bundle hash from revocation list")
ap.add_argument("--signer-pub", help="Add a signer pubkey to revocation list")
ap.add_argument("--unrevoke-signer", help="Remove a signer pubkey from revocation list")
ap.add_argument("--replay-enforce", choices=["on","off"], help="Toggle anti-replay enforcement")
ap.add_argument("--list", action="store_true", help="Print trust_store summary")
ap.add_argument("--clear-replay", action="store_true", help="Delete replay_db.json")
args = ap.parse_args()

d = load_ts()

changed = False
if args.bundle_hash:
    if args.bundle_hash not in d["revoked_bundles_sha256"]:
        d["revoked_bundles_sha256"].append(args.bundle_hash); changed = True
        print("revoked bundle", args.bundle_hash)
if args.unrevoke_bundle:
    if args.unrevoke_bundle in d["revoked_bundles_sha256"]:
        d["revoked_bundles_sha256"].remove(args.unrevoke_bundle); changed = True
        print("un-revoked bundle", args.unrevoke_bundle)
if args.signer_pub:
    if args.signer_pub not in d["revoked_signers"]:
        d["revoked_signers"].append(args.signer_pub); changed = True
        print("revoked signer", args.signer_pub)
if args.unrevoke_signer:
    if args.unrevoke_signer in d["revoked_signers"]:
        d["revoked_signers"].remove(args.unrevoke_signer); changed = True
        print("un-revoked signer", args.unrevoke_signer)
if args.replay_enforce:
    d["replay"]["enforce"] = (args.replay_enforce == "on"); changed = True
    print("replay.enforce =", d["replay"]["enforce"])
if changed:
    TS.write_text(json.dumps(d, indent=2))

if args.clear_replay:
    if REPLAY_DB.exists():
        REPLAY_DB.unlink()
        print("cleared", REPLAY_DB)
if args.list:
    out = {
        "device": d.get("device", {}),
        "allowed_signers": d.get("allowed_signers", []),
        "revoked_signers": d["revoked_signers"],
        "revoked_bundles_sha256": d["revoked_bundles_sha256"],
        "replay": d["replay"],
        "replay_db_exists": REPLAY_DB.exists(),
    }
    print(json.dumps(out, indent=2))
