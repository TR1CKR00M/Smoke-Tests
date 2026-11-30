#!/usr/bin/env python3
"""Merge Rockfish outputs into the complete Yile Figure 1 point matrix."""
from pathlib import Path
import csv, json, math

HERE=Path(__file__).resolve().parent
WORKSPACE=HERE.parents[2]
Q_LABEL={"mi3":-3,"mi2":-2,"mi1":-1,"neu":0,"pl1":1}
DIST=tuple((f"D_{x}",x) for x in range(-60,61,10))
EXTRA_DIST=(('Unperturbed',0),('Rattled',999))
THRESHOLD=0.1

def read_csv(p,delimiter=","):
    with Path(p).open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f,delimiter=delimiter))
def number(x):
    try:
        v=float(x);return v if math.isfinite(v) else None
    except (TypeError,ValueError):return None
def family(n):
    if "-LOCO-" in n:return n.split("-LOCO-")[0]+"-LOCO"
    return n.rsplit("-seed",1)[0] if "-seed" in n else n

def main():
    roster=read_csv(HERE/"model_matrix.tsv",delimiter="\t")
    dft=read_csv(WORKSPACE/"projects/polar_benchmark/results/processed/relax_per_structure.csv")
    dft_by={(int(r["charge"]),r["distortion"]):r for r in dft}
    dft_min={q:min(number(r["dft_energy_eV"]) for r in dft if int(r["charge"])==q and r["dft_converged"]=="True") for q in Q_LABEL.values()}
    raw=[];status={}
    for m in roster:
        name=m["model_name"]
        qscope=[Q_LABEL[x] for x in m["charges"].split(",")]
        src=HERE/"results"/name/"processed/relax_per_structure.csv"
        extra_src=HERE/"supplement_results"/name/"processed/relax_per_structure.csv"
        observed=(read_csv(src) if src.is_file() else [])+(read_csv(extra_src) if extra_src.is_file() else [])
        by={(int(r["charge"]),r["distortion"]):r for r in observed}
        status[name]={"csv_present":src.is_file(),"supplement_csv_present":extra_src.is_file(),"n_rows":len(observed),"expected":sum(15 if q==-3 else 13 for q in qscope)}
        mins={q:min(e for e in [number(r.get("mlip_energy_eV")) for r in observed if int(r.get("charge",999))==q and r.get("bfgs_converged")=="True"] if e is not None) for q in qscope if any(int(r.get("charge",999))==q and r.get("bfgs_converged")=="True" and number(r.get("mlip_energy_eV")) is not None for r in observed)}
        for q in qscope:
            qlabel=next(k for k,v in Q_LABEL.items() if v==q)
            cases=list(DIST)+(list(EXTRA_DIST) if q==-3 else [])
            for dist,x in cases:
                r=by.get((q,dist));d=dft_by.get((q,dist))
                if d is None and r is not None and dist in {"Unperturbed","Rattled"}:
                    d={"dft_converged":r.get("dft_converged"),"dft_energy_eV":r.get("dft_energy_eV"),"dft_excluded_reason":r.get("dft_excluded_reason","")}
                    if d["dft_converged"]=="True" and number(d["dft_energy_eV"]) is not None:
                        dft_by[(q,dist)]=d
                dft_ok=bool(d and d["dft_converged"]=="True" and number(d.get("dft_energy_eV")) is not None)
                energy=number(r.get("mlip_energy_eV")) if r else None
                bfgs=bool(r and r.get("bfgs_converged")=="True" and energy is not None)
                rmsd=number(r.get("rmsd_all_A")) if r else None
                paired=bool(dft_ok and bfgs and rmsd is not None)
                de=number(d.get("dft_energy_eV")) if d else None
                raw.append({"model_name":name,"method_family":family(name),"kind":m["kind"],"seed":m["seed"],
                    "scope":m["scope"],"training_overlap":m["overlap"],"model_sha256":m["source_sha256"],
                    "charge":q,"charge_label":qlabel,"spin_multiplicity_input":{ -3:1,-2:2,-1:1,0:2,1:1}[q],
                    "distortion":dist,"distortion_percent":x,
                    "dft_converged":dft_ok,"dft_excluded_reason":d.get("dft_excluded_reason","") if d else "DFT row missing",
                    "dft_energy_eV":de,"dft_relative_energy_eV":de-dft_min[q] if dft_ok else None,
                    "mlip_energy_eV":energy,"mlip_relative_energy_eV":energy-mins[q] if bfgs and q in mins else None,
                    "bfgs_converged":bfgs if r else None,"bfgs_steps":r.get("bfgs_steps","") if r else "",
                    "rmsd_all_A":rmsd,"paired_rmsd_valid":paired,
                    "rmsd_success_le_0p1_A":bool(paired and rmsd<=THRESHOLD),
                    "rmsd_local_A":number(r.get("rmsd_local_A")) if r else None,
                    "output_state":"not_run" if not r else "relaxed" if bfgs else "model_failure",
                    "error":r.get("error","") if r else "no output row"})
    out=HERE/"tables";out.mkdir(exist_ok=True)
    def write(name,rows,fields,delimiter=","):
        with (out/name).open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=fields,delimiter=delimiter,lineterminator="\n");w.writeheader();w.writerows(rows)
    write("YILE_FIG1_RELAXATION_POINT_MATRIX.csv",raw,list(raw[0]))

    # Normalize DFT and MLIP energies over the full 67-case roster for q=-3.
    # Extras are evaluated separately and are not part of the displayed distortion curves.
    for q in Q_LABEL.values():
        vals=[number(r["dft_energy_eV"]) for (qq,_),r in dft_by.items() if qq==q and r.get("dft_converged")=="True"]
        if vals:dft_min[q]=min(vals)
    for m in roster:
        name=m["model_name"];qscope=[Q_LABEL[x] for x in m["charges"].split(",")]
        for q in qscope:
            g=[r for r in raw if r["model_name"]==name and r["charge"]==q and r["bfgs_converged"] is True and r["mlip_energy_eV"] is not None]
            if g:
                mn=min(r["mlip_energy_eV"] for r in g)
                for r in g:r["mlip_relative_energy_eV"]=r["mlip_energy_eV"]-mn
    for r in raw:
        dft_energy=r["dft_energy_eV"]
        r["dft_relative_energy_eV"]=dft_energy-dft_min[r["charge"]] if r["dft_converged"] and dft_energy is not None else None
    profiles={}
    for r in raw:profiles.setdefault((r["method_family"],r["charge"],r["distortion"]),[]).append(r)
    summary=[]
    for (fam,q,dist),g in sorted(profiles.items(),key=lambda z:(z[0][0],z[0][1],float(z[1][0]["distortion_percent"]),z[0][2])):
        rel=[r["mlip_relative_energy_eV"] for r in g if r["mlip_relative_energy_eV"] is not None]
        rms=[r["rmsd_all_A"] for r in g if r["paired_rmsd_valid"]]
        avg=sum(rel)/len(rel) if rel else None
        sd=math.sqrt(sum((x-avg)**2 for x in rel)/(len(rel)-1)) if len(rel)>1 else 0.0 if rel else None
        a=g[0]
        summary.append({"method_family":fam,"charge":q,"charge_label":a["charge_label"],"distortion":dist,
            "distortion_percent":a["distortion_percent"],"n_models_expected":len(g),"n_profiles_present":len(rel),
            "n_bfgs_converged":sum(r["bfgs_converged"] is True for r in g),"n_paired_rmsd":len(rms),
            "rmsd_success_fraction":sum(x<=THRESHOLD for x in rms)/len(rms) if rms else None,
            "mean_rmsd_all_A":sum(rms)/len(rms) if rms else None,
            "mlip_relative_energy_mean_eV":avg,"mlip_relative_energy_sd_eV":sd,
            "dft_converged":a["dft_converged"],"dft_excluded_reason":a["dft_excluded_reason"],
            "dft_relative_energy_eV":a["dft_relative_energy_eV"],"training_overlap":a["training_overlap"],"scope":a["scope"]})
    write("YILE_FIG1_RELAXATION_PROFILE_MATRIX.csv",summary,list(summary[0]))

    cover=[]
    for m in roster:
        qscope=[Q_LABEL[x] for x in m["charges"].split(",")]
        for q in qscope:
            g=[r for r in raw if r["model_name"]==m["model_name"] and r["charge"]==q]
            en=sum(r["mlip_relative_energy_eV"] is not None for r in g)
            conv=sum(r["bfgs_converged"] is True for r in g)
            pair=sum(r["paired_rmsd_valid"] for r in g)
            attempted=sum(r["output_state"]!="not_run" for r in g)
            cover.append({"model_name":m["model_name"],"method_family":family(m["model_name"]),"charge":q,
                "n_grid_points":15 if q==-3 else 13,"n_attempted":attempted,"n_energy_profiles":en,"n_relax_converged":conv,"n_paired_rmsd_valid":pair,
                "n_rmsd_success":sum(r["rmsd_success_le_0p1_A"] for r in g),
                "rmsd_success_fraction":sum(r["rmsd_success_le_0p1_A"] for r in g)/pair if pair else None,
                "coverage":"complete" if en==(15 if q==-3 else 13) and conv==(15 if q==-3 else 13) else "partial" if attempted else "missing",
                "training_overlap":m["overlap"],"evaluation_scope":m["scope"]})
    write("YILE_FIG1_RELAXATION_COVERAGE.tsv",cover,list(cover[0]),"\t")
    (out/"collection_status.json").write_text(json.dumps({"point_rows":len(raw),"profile_rows":len(summary),"coverage_rows":len(cover),"per_model":status},indent=2)+"\n",encoding="utf-8")
    print(f"point_rows={len(raw)} profile_rows={len(summary)} coverage_rows={len(cover)}")

if __name__=="__main__":main()
