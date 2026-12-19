"""Validate aggregate counts, paired differences, seed checks and displayed ranks."""
import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
def rows(name):
    with (HERE / name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

panels = {
    "mimic_new": (6679,1420,7101,1420), "mimic_late": (22789,1707,66671,1707),
    "eicu_common": (6712,690,33000,48), "eicu_late": (6877,709,33661,49)}
methods = {"ResiWorld","GRU","TFT","Health-WM","EHR-WM","LOCF","Chronos-2","HiSAR-FT","SepsisAgent-WM","medDreamer"}
data = rows("scores.csv")
assert len(data) == 39
tx = (HERE/"table_rows.tex").read_text(encoding="utf8")
names = {"HiSAR-FT":"HiSAR (rollout readout)", "LOCF":"Last value (LOCF)", "TFT":"Temporal Fusion Transformer", "GRU":"Action-conditioned GRU"}
for i,(key,n) in enumerate(panels.items()):
    block = {r["model"]:r for r in data if r["endpoint"]==key}
    assert set(block)==methods-({"LOCF"} if key=="eicu_late" else set())
    rw = float(block["ResiWorld"]["mae"])
    order = sorted(block,key=lambda m:float(block[m]["mae"]))
    for rank,name in enumerate(order):
        r = block[name]
        assert tuple(int(r[k]) for k in ("events","patients","observed_slots","clusters"))==n
        assert r["cluster"] == ("patient" if key.startswith("mimic") else "hospital")
        assert int(r["draws"]) == 5000
        a,b,d,g,l,h=(float(r[k]) for k in ("mae","lo95","hi95","gain_mmHg","gain_lo95","gain_hi95"))
        assert math.isfinite(a) and 0<=b<=a<=d and l<=g<=h
        assert math.isclose(a-rw,g,abs_tol=1.e-6)
        line, = [line for line in tx.splitlines() if " & " in line and names.get(name,name) in line.split(" & ")[1]]
        v = line.rstrip("\\").split(" & ")[i+2]
        cell = f"{a:.3f}"
        assert v == (r"\textbf{"+cell+"}" if rank==0 else r"\underline{"+cell+"}" if rank==1 else cell)
    print(key, "lowest", order[:2], "best non-ResiWorld", next(m for m in order if m != "ResiWorld"))
sensitivity=rows("hisar_state.csv")
assert len(sensitivity)==4 and {r["endpoint"] for r in sensitivity}==set(panels)
for r in sensitivity:
    assert r["model"]=="HiSAR" and int(r["events"])==panels[r["endpoint"]][0]
    rw=next(t for t in data if t["model"]=="ResiWorld" and t["endpoint"]==r["endpoint"])
    assert math.isclose(float(r["mae"])-float(rw["mae"]),float(r["gain_mmHg"]),abs_tol=1.e-6)
runs=rows("run_checks.csv")
assert len(runs) == 12 and {(r["model"],int(r["seed"])) for r in runs}=={
    (t,s) for t in ("dreamer","hisar","hisar_roll","sepsis") for s in (1203,1204,1205)}
assert all(0<=float(r["prefix_drift"])<1.e-4 for r in runs)
print("Verified 39 MAEs, 4 matched panels, 12 run checks and all displayed ranks.")
