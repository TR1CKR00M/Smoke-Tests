#!/usr/bin/env python3
"""GPU-load and single-point preflight for every frozen Figure 1 model row."""
from pathlib import Path
import csv
import gc
import hashlib
import json
import math
import os
import sys
import traceback

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"project"/"script"))
from mace_relax_comparison import build_calculator
from ase.io import read
import torch

BASE=Path("/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01")
RUN=BASE/"runs/yile_fig1_relax_20261125_r01"
DATA=BASE/"data/raw/1_FM_benchmark/V_Sb1/DFT_PBE"
MATRIX=RUN/"model_matrix.tsv"
OUT=RUN/"preflight_results.json"
CHARGE={"mi3":-3,"mi2":-2,"mi1":-1,"neu":0,"pl1":1}
SPIN={-3:1,-2:2,-1:1,0:2,1:1}

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def main():
    if not torch.cuda.is_available():raise RuntimeError("GPU preflight requires allocated CUDA device")
    model_rows=list(csv.DictReader(MATRIX.open(),delimiter="\t"))
    sample=read(next((DATA/"mi3"/"D_-60").glob("POSCAR*")),format="vasp")
    results=[]
    for r in model_rows:
        q_label=r["charges"].split(",")[0]
        q=CHARGE[q_label]; spin=SPIN[q]
        path=Path(r["remote_model"])
        spec=("polar:" if r["kind"]=="polar" else "")+str(path)
        item={"model_name":r["model_name"],"path":str(path),"exists":path.is_file(),"sha256":sha(path) if path.is_file() else None,
              "charge":q,"total_spin":spin,"status":"NOT_RUN"}
        try:
            if not path.is_file():raise FileNotFoundError(path)
            calc=build_calculator(spec,"cuda","float32","omat_pbe","none")
            atoms=sample.copy()
            atoms.info.update(total_charge=q,charge=q,total_spin=spin,spin=spin,external_field=[0.,0.,0.])
            atoms.calc=calc
            energy=float(atoms.get_potential_energy())
            forces=atoms.get_forces()
            item.update({"energy_eV":energy,"force_shape":list(forces.shape),"force_finite":bool(torch.isfinite(torch.as_tensor(forces)).all().item()),
                         "available_heads":list(getattr(calc,"available_heads",[]) or []),"selected_head":str(getattr(calc,"head",None)),
                         "status":"PASS" if math.isfinite(energy) and all(math.isfinite(float(x)) for row in forces for x in row) else "FAIL_NONFINITE"})
        except Exception as exc:
            item.update({"status":"FAIL","error":f"{type(exc).__name__}: {exc}","traceback":traceback.format_exc()})
        results.append(item)
        print(r["model_name"],item["status"],item.get("error",""),flush=True)
        try: del calc
        except Exception: pass
        try: del atoms
        except Exception: pass
        gc.collect();torch.cuda.empty_cache()
    payload={"device":torch.cuda.get_device_name(0),"cuda":torch.version.cuda,"python":sys.version,
             "mace_torch":__import__("mace").__version__,"count":len(results),"passed":sum(x["status"]=="PASS" for x in results),
             "failed":sum(x["status"]!="PASS" for x in results),"results":results}
    OUT.write_text(json.dumps(payload,indent=2)+"\n")
    if payload["failed"]:raise SystemExit(2)

if __name__=="__main__":main()
