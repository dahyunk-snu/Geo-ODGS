import os
import csv
import sys
import time
import subprocess
from argparse import ArgumentParser

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELDS = ["scene", "PSNR", "SSIM", "LPIPS", "FPS", "training_time", "Points"]


def run(script, script_args):
    command = [sys.executable, os.path.join(REPO_ROOT, script)] + script_args
    print("\n>>> " + " ".join(command))
    return subprocess.run(command, cwd=REPO_ROOT).returncode


def run_dataset(dataset):
    parser = ArgumentParser(description=f"Run training and evaluation on {dataset} dataset")
    parser.add_argument("--data_dir", default=f"data/{dataset}", type=str)
    parser.add_argument("--output_dir", default=f"output/{dataset}", type=str)
    parser.add_argument("--aggregate_only", action="store_true", help="Skip training and evaluation, rebuild the summary from existing results")
    parser.add_argument("--scenes", nargs="+", default=None, help="Run only these scenes")
    # Forward additional arguments to train.py.
    args, train_args = parser.parse_known_args()

    data_dir = os.path.join(REPO_ROOT, args.data_dir)
    output_dir = os.path.join(REPO_ROOT, args.output_dir)

    scenes = args.scenes or sorted(s for s in os.listdir(data_dir))
    print(f"{'Aggregating' if args.aggregate_only else 'Training on'} {dataset} dataset...")
    print(f"Found {len(scenes)} scenes: {', '.join(scenes)}")

    rows = []
    for scene in scenes:
        source_path = os.path.join(data_dir, scene)
        model_path = os.path.join(output_dir, scene)

        if not args.aggregate_only:
            start = time.perf_counter()
            if run("train.py", ["-s", source_path, "-m", model_path, "--eval"] + train_args) != 0:
                print(f"[Warning] Training failed for {scene}, recording as OOM.")
                rows.append({"scene": scene, "training_time": "OOM"})
                continue
            training_time = time.perf_counter() - start

            if run("evaluate.py", ["-s", source_path, "-m", model_path, "--training_time", f"{training_time:.3f}"]) != 0:
                print(f"[Warning] Evaluation failed for {scene}, recording as OOM.")
                rows.append({"scene": scene, "training_time": "OOM"})
                continue

        result_path = os.path.join(model_path, "results", "results.tsv")
        if not os.path.exists(result_path):
            print(f"[Warning] No result found for {scene}, recording as OOM.")
            rows.append({"scene": scene, "training_time": "OOM"})
            continue
        with open(result_path, newline="") as fp:
            result = next(csv.DictReader(fp, delimiter="\t"))
        rows.append({"scene": scene, **{k: float(result[k]) for k in FIELDS[1:]}})

    evaluated = [r for r in rows if r.get("training_time") != "OOM"]
    if not evaluated:
        raise RuntimeError("No scene was evaluated successfully.")
    rows.append({"scene": "mean", **{k: sum(r[k] for r in evaluated) / len(evaluated) for k in FIELDS[1:]}})

    os.makedirs(output_dir, exist_ok=True)
    results_tsv_path = os.path.join(output_dir, "results.tsv")
    with open(results_tsv_path, "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        for row in rows:
            if row.get("training_time") == "OOM":
                writer.writerow({"scene": row["scene"], "training_time": "OOM"})
                continue
            writer.writerow({"scene": row["scene"],
                             **{k: f"{row[k]:.0f}" if k == "Points" else f"{row[k]:.6f}"
                                for k in FIELDS[1:]}})
    print(f"Results saved to {results_tsv_path}")
