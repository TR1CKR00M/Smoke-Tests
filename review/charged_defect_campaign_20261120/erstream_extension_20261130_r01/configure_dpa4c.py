#!/usr/bin/env python3
"""Create a DPA4C-ER config from the pinned upstream reference example."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    config = json.loads(args.template.read_text(encoding="utf-8"))
    model = config["model"]
    descriptor = model["descriptor"]
    descriptor["rcut"] = 5.5  # below half the smallest C1 cell vector (11.4465 A)
    descriptor["seed"] = args.seed
    descriptor["add_chg_spin_ebd"] = False  # match MACE-ER's total-Q conditioning; no explicit spin feature
    model["long_range"]["charge_net"]["neuron"] = [64, 64]
    model["long_range"]["charge_net"]["seed"] = args.seed
    reciprocal = model["long_range"]["reciprocal"]
    reciprocal.update({"alpha": 0.5, "mesh_dimensions": [16, 16, 16], "spline_order": 6, "pbc": [True, True, True]})
    config["learning_rate"].update({"type": "exp", "start_lr": 0.001, "stop_lr": 1e-5})
    config["loss"].update({"type": "ener", "start_pref_e": 1, "limit_pref_e": 1,
                           "start_pref_f": 100, "limit_pref_f": 100,
                           "start_pref_v": 0, "limit_pref_v": 0})
    training = config["training"]
    training["training_data"].update({"systems": [str(args.data_dir / "train")], "batch_size": 4})
    training["validation_data"].update({"systems": [str(args.data_dir / "valid")], "batch_size": 4, "numb_btch": 172})
    training.update({"numb_steps": 56525, "enable_ema": True, "ema_decay": 0.99,
                     "save_freq": 2000, "disp_file": "lcurve.out", "disp_freq": 200,
                     "seed": args.seed})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
