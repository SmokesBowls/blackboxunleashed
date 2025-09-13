from pathlib import Path
import re, csv, json
R = Path(__file__).resolve().parent.parent / "results"
rows=[]
for p in sorted(R.glob("*.zw")):
    d={"file":p.name}
    txt=p.read_text()
    for line in txt.splitlines():
        if line.startswith("ZW-BENCH-RESULT"):
            m=re.search(r'id="([^"]+)"', line); d["id"]=m.group(1) if m else p.stem
        elif 'op=' in line:
            m=re.search(r'op="([^"]+)"', line); d["op"]=m.group(1) if m else ""
        elif 'device=' in line:
            m=re.search(r'device="([^"]+)"', line); d["device"]=m.group(1) if m else ""
        elif line.startswith("metrics="):
            m=re.search(r'metrics=(\{.*\})', line)
            if m:
                try: d.update(json.loads(m.group(1)))
                except: pass
        elif 'timestamp=' in line:
            m=re.search(r'timestamp="([^"]+)"', line); d["timestamp"]=m.group(1) if m else ""
        elif 'status=' in line:
            m=re.search(r'status="([^"]+)"', line); d["status"]=m.group(1) if m else ""
    # normalize legacy/new keys
    if "time_ms_best" not in d and "time_ms" in d:
        d["time_ms_best"] = d["time_ms"]
    rows.append(d)

def sort_key(r):
    gf = r.get("throughput_gflops") or 0.0
    gp = r.get("throughput_gops") or 0.0
    tm = r.get("time_ms_best", r.get("time_ms", 9e9))
    return (-float(gf or 0), -float(gp or 0), float(tm))

rows.sort(key=sort_key)

# CSV with both columns accepted
csv_path = R / "leaderboard.csv"
with open(csv_path, "w", newline="") as f:
    w=csv.DictWriter(f, fieldnames=[
        "id","op","device","time_ms","time_ms_best","throughput_gflops",
        "throughput_gops","timestamp","status","file"
    ])
    w.writeheader(); w.writerows(rows)

md_hdr = [
    "# ZW Bench Leaderboard\n",
    "| id | op | device | time_ms_best | GFLOP/s | GOPS | timestamp | status |",
    "|---|---|---|---:|---:|---:|---|---|",
]
md_rows = [
    f"| {r.get('id','')} | {r.get('op','')} | {r.get('device','')} | "
    f"{r.get('time_ms_best', r.get('time_ms',''))} | "
    f"{r.get('throughput_gflops','')} | {r.get('throughput_gops','')} | "
    f"{r.get('timestamp','')} | {r.get('status','')} |"
    for r in rows
]
(R/"leaderboard.md").write_text("\n".join(md_hdr+md_rows) + "\n")
(R/"index.md").write_text("\n".join(md_hdr+md_rows) + "\n")
print("Wrote:", csv_path, "and", R/"leaderboard.md")
