"""Run the Sec. 3.6 densification and position learning-rate ablations."""
import os
import csv
import sys
import subprocess
from argparse import ArgumentParser

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ["OmniPhotos", "OmniBlender", "OmniScenes", "360Roam", "Ricoh360"]
# Each tuple sets (split_metric, position_lr_metric).
CONFIGS = {
    "none": ("world", "world"),
    "split": ("angular", "world"),
    "lr": ("world", "angular"),
    "full": ("angular", "angular"),
}

if __name__ == "__main__":
    parser = ArgumentParser(description="Run the scale-normalization ablation")
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--output_dir", default="output/ablation", type=str)
    args, extra_args = parser.parse_known_args()

    for dataset in args.datasets:
        for config in args.configs:
            out = os.path.join(args.output_dir, config, dataset)
            if os.path.exists(os.path.join(REPO_ROOT, out, "results.tsv")):
                print(f"Skipping {config}/{dataset}: results.tsv exists")
                continue
            split_metric, position_lr_metric = CONFIGS[config]
            command = [sys.executable, os.path.join(REPO_ROOT, "scripts", f"{dataset.lower()}_run.py"), "--output_dir", out,
                       "--split_metric", split_metric, "--position_lr_metric", position_lr_metric] + extra_args
            print("\n>>> " + " ".join(command), flush=True)
            subprocess.run(command, cwd=REPO_ROOT)

    rows = []
    for config in CONFIGS:
        for dataset in DATASETS:
            path = os.path.join(REPO_ROOT, args.output_dir, config, dataset, "results.tsv")
            if os.path.exists(path):
                with open(path, newline="") as fp:
                    rows += [{"config": config, "dataset": dataset, **r} for r in csv.DictReader(fp, delimiter="\t")]
    if rows:
        summary_path = os.path.join(REPO_ROOT, args.output_dir, "summary.tsv")
        with open(summary_path, "w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        print(f"Summary saved to {summary_path}")
