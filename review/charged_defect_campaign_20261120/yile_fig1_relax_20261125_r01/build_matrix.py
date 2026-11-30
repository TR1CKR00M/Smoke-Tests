#!/usr/bin/env python3
"""Build the frozen model roster for a matched 65-geometry Rockfish relaxation run."""
from pathlib import Path
import csv
import hashlib
import json
import shutil

HERE=Path(__file__).resolve().parent
WORKSPACE=HERE.parents[2]
CAMPAIGN=HERE.parents[0]
REMOTE_BASE="/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01"
REMOTE_RUN=f"{REMOTE_BASE}/runs/yile_fig1_relax_20261125_r01"
Q_LABELS="mi3,mi2,mi1,neu,pl1"

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def add(rows,name,source,remote,kind="mace",charges=Q_LABELS,seed=None,scope="broad pretrained baseline",overlap="not identified"):
    p=Path(source)
    rows.append({"model_name":name,"kind":kind,"charges":charges,"seed":"" if seed is None else str(seed),
                 "scope":scope,"overlap":overlap,"source_path":str(p),"source_sha256":sha(p),"remote_model":remote})

def main():
    rows=[]
    add(rows,"MACE-MH-1",WORKSPACE/"projects/polar_benchmark/model/mace-mh-1.model",f"{REMOTE_BASE}/models/reference/mace-mh-1.model",scope="Yile figure baseline",overlap="foundation checkpoint; no local trajectory fine-tuning")
    add(rows,"MACE-MPA-0-Medium",Path("/Users/alina/Project/26MotifEvolve/mace/mace/calculators/foundations_models/mace-mpa-0-medium.model"),f"{REMOTE_BASE}/src/mace/mace/calculators/foundations_models/mace-mpa-0-medium.model",scope="Yile figure baseline",overlap="foundation checkpoint; no local trajectory fine-tuning")
    add(rows,"MACE-OMAT-0-Medium",Path("/Users/alina/Project/migrationbench-archive/downloads_20261110/mace-models/mace-omat-0-medium.model"),f"{REMOTE_RUN}/models/mace-omat-0-medium.model",scope="Yile figure baseline",overlap="foundation checkpoint; no local trajectory fine-tuning")
    add(rows,"MACE-POLAR-1-M-zero-shot",Path("/Users/alina/Project/migrationbench-archive/downloads_20261110/mace-models/MACE-POLAR-1-M.model"),f"{REMOTE_BASE}/models/reference/MACE-POLAR-1-M.model",kind="polar",scope="Yile figure baseline",overlap="zero-shot; no local fine-tuning")
    add(rows,"MACE-POLAR-1-M-C1-finetuned-seed42",CAMPAIGN/"results/c1_polar_seed42/polarmace_ft_seed42.model",f"{REMOTE_BASE}/runs/c1_polarmace_ft_seed42/polarmace_ft_seed42.model",kind="polar",seed=42,scope="local C1 fine-tuned diagnostic, not Yile's original FT checkpoint",overlap="55/65 Figure-1 q×distortion labels in C1 train or validation; only 9 in primary test")
    for family,prefix in (("MACE-Q-categorical","mace_q"),("MACELES-Q-categorical","maceles_q")):
        for seed in (42,43):
            local=CAMPAIGN/f"results/c1_seed{seed}/models/{prefix}_seed{seed}.model"
            remote=f"{REMOTE_BASE}/runs/c1_{prefix}_seed{seed}/{prefix}_seed{seed}.model"
            add(rows,f"{family}-seed{seed}",local,remote,seed=seed,
                scope="local C1 categorical-Q diagnostic",overlap="45/65 in train, 10/65 in validation, 9/65 in primary test; 1 excluded DFT point")
    qinfo={-3:("mi3","qm3"),-2:("mi2","qm2"),-1:("mi1","qm1"),0:("neu","qp0"),1:("pl1","qp1")}
    for family,prefix in (("MACE-Q-continuous-LOCO","mace"),("MACELES-Q-continuous-LOCO","maceles")):
        for q,(charge_label,qtoken) in qinfo.items():
            for seed in (42,43):
                name=f"{family}-{qtoken}-seed{seed}"
                model=f"{prefix}_ct_{qtoken}_seed{seed}.model"
                local=CAMPAIGN/f"results/c1_charge_transfer/runs/c1_{model.removesuffix('.model')}/{model}"
                remote=f"{REMOTE_BASE}/runs/c1_{model.removesuffix('.model')}/{model}"
                add(rows,name,local,remote,charges=charge_label,seed=seed,
                    scope=f"C2 leave-q-out relaxation profile at q={q}; spin follows campaign multiplicity alias",
                    overlap="held-out q absent from C2 train and validation; all 13 grid starts exceed the frozen 4-path held-out set")
    if len(rows)!=29: raise AssertionError(f"expected 29 model jobs, found {len(rows)}")
    for r in rows:
        if not r["seed"]: r["seed"]="NA"
    with (HERE/"model_matrix.tsv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["model_name","kind","charges","seed","scope","overlap","remote_model","source_sha256"],delimiter="\t",lineterminator="\n")
        w.writeheader()
        for r in rows:w.writerow({k:r[k] for k in w.fieldnames})
    manifest={"campaign_id":"yile_fig1_relax_20261125_r01","status":"ROSTER_FROZEN; preflight and run pending",
              "scope":"Five charges × 13 common bond distortions (D_-60..D_60); not the two q=-3 Rattled/Unperturbed extras.",
              "input_root":f"{REMOTE_BASE}/data/raw/1_FM_benchmark/V_Sb1/DFT_PBE",
              "reference":"PBE+D3; q=+1,D_-60 unconverged, retained and excluded from paired energy/RMSD acceptance.",
              "relaxation":{"optimizer":"ASE BFGS","fmax_eV_per_A":0.05,"steps":200,"dtype":"float32","device":"CUDA"},
              "charge_spin":{"charge_aliases":["charge","total_charge"],"spin_aliases":["spin","total_spin"],
                             "multiplicity_by_q":{"-3":1,"-2":2,"-1":1,"0":2,"1":1},
                             "spin_note":"This reproduces the C1/C2 dataset convention; it is not derived from each DFT OUTCAR magnetization."},
              "models":rows}
    (HERE/"campaign_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    remote_models=HERE/"remote_models";remote_models.mkdir(exist_ok=True)
    shutil.copy2(WORKSPACE/"projects/polar_benchmark/script/mace_relax_comparison.py",HERE/"mace_relax_comparison.py")
    shutil.copytree(WORKSPACE/"projects/polar_benchmark/src/polar_benchmark",HERE/"polar_benchmark",dirs_exist_ok=True)
    print(f"Wrote {len(rows)} tasks and copied local runner snapshot to {HERE}")

if __name__=="__main__":main()
