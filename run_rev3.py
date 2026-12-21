"""R2 review campaign, one process at a time: LSTM backbone (5 seeds), M2N2 held-out (3 seeds), USAD and OmniAnomaly held-out (3 seeds).
Log: results_rev/REV3_log.txt; marker: results_rev/REV3_DONE.txt."""
import ctypes, os, subprocess, sys, time
ROOT = os.path.abspath(os.path.dirname(__file__)); PY = sys.executable
try:
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # keep the computer awake while this runs
except Exception:
    pass
steps = [
    ("LSTM backbone", [PY, "-u", "mvd_revision.py", "--campaign", "DISP3_LSTM_MSL", "DISP3_LSTM_SMAP", "DISP3_LSTM_SMD", "--threads", "4"]),
    ("M2N2 held-out", [PY, "-u", "rev3_baselines_heldout.py", "--group", "m2n2", "--datasets", "MSL,SMAP,SMD", "--seeds", "0-2"]),
    ("USAD, OmniAnomaly held-out", [PY, "-u", "rev3_baselines_heldout.py", "--group", "tranad", "--methods", "USAD,OmniAnomaly", "--datasets", "MSL,SMAP,SMD", "--seeds", "0-2"]),
]
extra = sys.argv[1:]                                   # optional: "tranad2" adds LSTM-AD and TranAD held-out
if "tranad2" in extra:
    steps.append(("LSTM-AD, TranAD held-out", [PY, "-u", "rev3_baselines_heldout.py", "--group", "tranad", "--methods", "LSTM_AD,TranAD", "--datasets", "MSL,SMAP,SMD", "--seeds", "0-2"]))
log = open(os.path.join(ROOT, "results_rev", "REV3_log.txt"), "a", encoding="utf-8", buffering=1)
for name, cmd in steps:
    t0 = time.time(); log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} START {name}\n")
    p = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    log.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} END {name} rc={p.returncode} ({(time.time() - t0) / 3600:.2f} h)\n")
open(os.path.join(ROOT, "results_rev", "REV3_DONE.txt"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
