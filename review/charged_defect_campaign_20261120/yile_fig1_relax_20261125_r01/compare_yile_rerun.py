#!/usr/bin/env python3
"""Compare Rockfish profiles and global ground states with Yile's published CSV."""
from pathlib import Path
import csv, math, sys

HERE=Path(__file__).resolve().parent
WORKSPACE=HERE.parents[2]
sys.path.insert(0,str(WORKSPACE/"projects/polar_benchmark/src"))
from ase.io import read as ase_read
from polar_benchmark.metrics import mic_rmsd

Q_LABEL={-3:"mi3",-2:"mi2",-1:"mi1",0:"neu",1:"pl1"}
LABEL_Q={v:k for k,v in Q_LABEL.items()}
MAP={"MACE-MH-1 (Local)":"MACE-MH-1","MACE-MPA-0-Medium (Local)":"MACE-MPA-0-Medium","MACE-OMAT-0-Medium (Local)":"MACE-OMAT-0-Medium"}

def read(p):
    with p.open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
def f(x):
    try:
        y=float(x);return y if math.isfinite(y) else None
    except (ValueError,TypeError):return None
def norm_label(s):
    if s.startswith("Bond_Distortion_"):
        return "D_"+str(int(float(s.removeprefix("Bond_Distortion_").removesuffix("%"))))
    return s
def family(name):
    if "-LOCO-" in name:return name.split("-LOCO-")[0]+"-LOCO"
    return name.rsplit("-seed",1)[0] if "-seed" in name else name

def find_contcar(q,dist):
    d=WORKSPACE/"projects/polar_benchmark/data/1_FM_benchmark/V_Sb1/DFT_PBE"/Q_LABEL[q]/dist
    paths=list(d.glob("CONTCAR*"))
    return paths[0] if paths else None

def main():
    old=read(HERE/"reference_inputs/yile_grid_study_all_distortions.csv")
    old_summary=read(HERE/"reference_inputs/yile_grid_study_summary.csv")
    points=read(HERE/"tables/YILE_FIG1_RELAXATION_POINT_MATRIX.csv")
    with (HERE/"model_matrix.tsv").open(newline="",encoding="utf-8") as handle:
        roster=list(csv.DictReader(handle,delimiter="\t"))
    # Immutable DFT references repeated in point rows: deduplicate by q and label.
    dft={}
    for r in points:
        q=int(r["charge"]);dist=r["distortion"]
        if r["dft_converged"]=="True" and f(r["dft_energy_eV"]) is not None:
            dft[(q,dist)]=f(r["dft_energy_eV"])
    dft_gs={q:min((e,dist) for (qq,dist),e in dft.items() if qq==q) for q in Q_LABEL}
    dft_gs_atoms={q:ase_read(find_contcar(q,label),format="vasp") for q,(e,label) in dft_gs.items()}
    summary=[]
    models={}
    for r in roster:
        models[r["model_name"]]=r
    old_by={(r["model_name"],int(r["charge"]),norm_label(r["distortion_label"])):r for r in old}
    old_gs={(r["model_name"],int(r["charge"])):r for r in old_summary}
    point_by={(r["model_name"],int(r["charge"]),r["distortion"]):r for r in points}
    base={} 
    for oldname,newname in MAP.items():
        for q in Q_LABEL:
            diffs=[]
            for x in range(-60,61,10):
                a=old_by.get((oldname,q,f"D_{x}"));b=point_by.get((newname,q,f"D_{x}"))
                if a and b and b["output_state"]=="relaxed":
                    va=f(a["rel_energy_eV"]);vb=f(b["mlip_relative_energy_eV"])
                    if va is not None and vb is not None:diffs.append(vb-va)
            base[(newname,q)]={"yile_model":oldname,"n_common_distortion_points":len(diffs),
                "relative_energy_MAE_eV":sum(abs(x) for x in diffs)/len(diffs) if diffs else None,
                "relative_energy_RMSE_eV":math.sqrt(sum(x*x for x in diffs)/len(diffs)) if diffs else None,
                "relative_energy_max_abs_delta_eV":max(map(abs,diffs)) if diffs else None,
                "yile_ground_state":norm_label(old_gs.get((oldname,q),{}).get("predicted_gs_distortion","")),
                "yile_rmsd_to_dft_ground_state_A":f(old_gs.get((oldname,q),{}).get("rmsd_A"))}

    ground_rows=[]
    ground_point_rows=[]
    for name,m in models.items():
        qscope=[LABEL_Q[x] for x in m["charges"].split(",")]
        for q in qscope:
            qpoints=[r for r in points if r["model_name"]==name and int(r["charge"])==q]
            for point in qpoints:
                dist=point["distortion"]
                rawdir=HERE/("supplement_results" if dist in ("Rattled","Unperturbed") else "results")/name/"raw"/name
                ext=rawdir/f"{Q_LABEL[q]}_{dist}.extxyz"
                rmsd=None
                if point["bfgs_converged"]=="True" and ext.is_file():
                    rmsd=mic_rmsd(ase_read(ext,index=-1),dft_gs_atoms[q])
                ground_point_rows.append({"model_name":name,"method_family":family(name),
                    "charge":q,"distortion":dist,"distortion_percent":point["distortion_percent"],
                    "bfgs_converged":point["bfgs_converged"],"dft_ground_state":dft_gs[q][1],
                    "rmsd_to_dft_ground_state_A":rmsd,
                    "rmsd_success_le_0p1_A":rmsd<=0.1 if rmsd is not None else None,
                    "geometry_source":str(ext) if ext.is_file() else ""})
            candidates=[r for r in points if r["model_name"]==name and int(r["charge"])==q and r["bfgs_converged"]=="True" and f(r["mlip_energy_eV"]) is not None]
            dft_energy,dft_label=dft_gs[q]
            if not candidates:
                best=None;mlip_gs="";energy=None;rmsd=None;vs_old={}
            else:
                best=min(candidates,key=lambda r:(f(r["mlip_energy_eV"]),r["distortion"]))
                mlip_gs=best["distortion"];energy=f(best["mlip_energy_eV"])
                rawdir=HERE/("supplement_results" if mlip_gs in ("Rattled","Unperturbed") else "results")/name/"raw"/name
                ext=rawdir/f"{Q_LABEL[q]}_{mlip_gs}.extxyz"
                dft_path=find_contcar(q,dft_label)
                rmsd=mic_rmsd(ase_read(ext,index=-1),ase_read(dft_path,format="vasp")) if ext.is_file() and dft_path else None
                vs_old=base.get((name,q),{})
            g={"model_name":name,"model_family":m["kind"],"charge":q,"n_structures_expected":15 if q==-3 else 13,
                "n_bfgs_converged":len(candidates),"dft_ground_state":dft_label,"dft_ground_state_energy_eV":dft_energy,
                "mlip_ground_state":mlip_gs,"mlip_ground_state_energy_eV":energy,
                "mlip_ground_state_minus_its_min_eV":0.0 if best else None,
                "ground_state_hit":mlip_gs==dft_label if best else None,
                "rmsd_to_dft_ground_state_A":rmsd,"rmsd_success_le_0p1_A":rmsd<=0.1 if rmsd is not None else None,
                "yile_model":vs_old.get("yile_model",""),"yile_ground_state":vs_old.get("yile_ground_state",""),
                "yile_rmsd_to_dft_ground_state_A":vs_old.get("yile_rmsd_to_dft_ground_state_A"),
                "yile_ground_state_rmsd_abs_delta_A":abs(rmsd-vs_old["yile_rmsd_to_dft_ground_state_A"]) if rmsd is not None and vs_old.get("yile_rmsd_to_dft_ground_state_A") is not None else None,
                "yile_ground_state_label_match":mlip_gs==vs_old.get("yile_ground_state") if best and vs_old.get("yile_ground_state") else None}
            ground_rows.append(g)
            if (name,q) in base:
                summary.append({"model_name":name,"charge":q,**base[(name,q)],
                    "yile_rerun_ground_state_label_match":g["yile_ground_state_label_match"],
                    "yile_rerun_ground_state_rmsd_abs_delta_A":g["yile_ground_state_rmsd_abs_delta_A"]})
    for filename,rows in (("YILE_FIG1_GROUND_STATE_RMSD.csv",ground_point_rows),
                          ("YILE_FIG1_GROUND_STATE_SUMMARY.csv",ground_rows),
                          ("YILE_FIG1_RERUN_AGREEMENT.csv",summary)):
        target=HERE/"tables"/filename
        with target.open("w",newline="",encoding="utf-8") as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
        print(target,"rows",len(rows))
if __name__=="__main__":main()
