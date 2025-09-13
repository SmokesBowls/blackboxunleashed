from pathlib import Path
import platform, json, datetime
from threadpoolctl import threadpool_info

def write_sysinfo():
    R = Path(__file__).resolve().parent.parent / "results"
    R.mkdir(exist_ok=True, parents=True)
    info = {
      "time": datetime.datetime.utcnow().isoformat()+"Z",
      "python": platform.python_version(),
      "system": platform.system(),
      "release": platform.release(),
      "machine": platform.machine(),
      "processor": platform.processor(),
      "threadpools": threadpool_info(),  # BLAS/OpenMP libs + threads
    }
    (R/"sysinfo.zw").write_text('ZW-META id="sysinfo"\n' + f'data={json.dumps(info,separators=(",",":"))}\n')
