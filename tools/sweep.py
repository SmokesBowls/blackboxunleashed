import subprocess

def run(cmd):
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print("WARN: command failed →", " ".join(cmd))

shapes_mm = [(256,256,256),(512,512,512),(1024,1024,1024)]
shapes_cv = [(512,512),(1024,1024)]

for t in ("1","max"):
  for (M,K,N) in shapes_mm:
    run(["python","tools/autotune.py","--op","matmul",
         "--M",str(M),"--K",str(K),"--N",str(N),
         "--threads",t,"--repeat","5"])
  for (H,W) in shapes_cv:
    run(["python","tools/autotune.py","--op","conv3x3",
         "--H",str(H),"--W",str(W),
         "--threads",t,"--repeat","5"])

print("✅ sweep complete.")
