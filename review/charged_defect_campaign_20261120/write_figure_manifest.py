#!/usr/bin/env python3
"""Write SHA256 provenance for source tables, render scripts, and publication assets."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import platform
import sys

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
FIG = ROOT / "figures"

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def rec(path):
    return {"path":path.relative_to(WORKSPACE).as_posix(),"sha256":sha(path),"size_bytes":path.stat().st_size}

def main():
    sources=[
        WORKSPACE/"projects/polar_benchmark/results/processed/relax_per_structure.csv",
        WORKSPACE/"projects/polar_benchmark/results/processed/relax_per_charge.csv",
        WORKSPACE/"projects/polar_benchmark/results/processed/relax_run_metadata.json",
        ROOT/"results/c1_split_audit/c1_split_metrics.csv",
        ROOT/"results/c1_polar_seed42/heldout/metrics.json",
        ROOT/"results/c1_charge_transfer/summary/charge_transfer_metrics.csv",
        ROOT/"YILE_FIG1_FULL_COVERAGE.tsv",
        ROOT/"yile_fig1_relax_20261125_r01/tables/YILE_FIG1_COMPLETE_POINT_MATRIX.csv",
        ROOT/"yile_fig1_relax_20261125_r01/tables/YILE_FIG1_COMPLETE_POINT_COVERAGE.tsv",
        ROOT/"yile_fig1_relax_20261125_r01/tables/YILE_FIG1_COMPLETE_MATRIX_SUMMARY.json",
    ]
    scripts=[ROOT/"build_yile_coverage_matrix.py",ROOT/"plot_yile_fig1_mh1_profiles.py",
             ROOT/"plot_c1_static_benchmark.py",ROOT/"plot_c1_three_model_primary.py",
             ROOT/"plot_c2_publication_figure.py",ROOT/"build_yile_fig1_complete_matrix.py",
             ROOT/"plot_yile_fig1_complete_matrix.py",Path(__file__)]
    outputs=[p for p in FIG.iterdir() if p.is_file()]
    meta_path=WORKSPACE/"projects/polar_benchmark/results/processed/relax_run_metadata.json"
    relax_meta=json.loads(meta_path.read_text())
    payload={
        "title":"Charged-defect Figure 1 coverage and result figures",
        "generated_date":"2026-11-25",
        "workspace_relative_root":ROOT.relative_to(WORKSPACE).as_posix(),
        "software":{"python":sys.version.split()[0],"platform":platform.platform(),
                    "matplotlib":importlib.metadata.version("matplotlib"),
                    "plot_atlas_source":"/Users/alina/Documents/Codex/plot_library_recovered/src/plot_atlas",
                    "plot_atlas_python":"/Users/alina/Documents/Codex/plot_library/.venv/bin/python"},
        "source_files":[rec(p) for p in sources],
        "model_checkpoints":[{"name":"MACE-MH-1","sha256":relax_meta["models"][0]["sha256"],
                              "path":"projects/polar_benchmark/model/mace-mh-1.model"},
                             {"name":"MACE-POLAR fine-tuned seed42","sha256":"e46dbab0dee7d28d68bf7067c92bce4e8f01556f50e9d04a72f7f8a58ce82a4c",
                              "path":"review/charged_defect_campaign_20261120/results/c1_polar_seed42/polarmace_ft_seed42.model"}],
        "render_scripts":[rec(p) for p in scripts],
        "rendered_assets":[rec(p) for p in sorted(outputs)],
        "figure_semantics":{
            "mh1_profile":"PBE-head model relaxation energies vs PBE+D3 references; independently zeroed per charge; one unconverged DFT point omitted.",
            "c1_primary":"Same primary held-out split and seed 42 for MACE-Q, MACE-LES-Q, and fine-tuned MACE-POLAR.",
            "c1_split_sensitivity":"Primary and split2 categorical results; each has two seeds and sample-SD bands.",
            "c2_transfer":"Continuous-Q LOCO fixed-cell evaluation; two seeds; joint Q/spin transfer.",
            "coverage":"Charge-resolved 350-row model × charge × task evidence matrix; complete/partial are scope-limited."
        }
    }
    (FIG/"figure_manifest.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(FIG/"figure_manifest.json")

if __name__=="__main__": main()
