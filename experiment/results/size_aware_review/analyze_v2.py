"""Compare size-aware / restart-cost-aware runs on small.csv.

Usage (pollux env python, from repo root):
    python experiment/results/size_aware_review/analyze_v2.py RUN_DIR [RUN_DIR ...]

The first RUN_DIR is the baseline (feature off). Prints a markdown table and
writes summary.csv and imagenet.csv next to this script.
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(run_dir):
    jcts = json.load(open(os.path.join(run_dir, "summary.json")))["jcts"]
    with open(os.path.join(run_dir, "jobinfo.log")) as f:
        info = json.loads(f.readline())
    jobs = {j["name"]: j for j in info["submitted_jobs"]}
    return jcts, jobs


def avg_gpus(job):
    hist = job["placement_update_history"]
    end = job.get("completion_time") or hist[-1][0]
    cur, prev_t, area = 0, job["submission_time"], 0.0
    for t, _prev, new in hist:
        area += cur * (t - prev_t)
        cur, prev_t = sum(new), t
    area += cur * (end - prev_t)
    span = end - job["submission_time"]
    return area / span if span > 0 else 0.0


def summarize(run_dir):
    jcts, jobs = load(run_dir)
    train = {k: v for k, v in jcts.items() if "infer" not in k}
    infer = np.array([v for k, v in jcts.items() if "infer" in k], float)
    tv = np.array(list(train.values()), float)
    restarts = sum((jobs[k].get("num_restarts") or 0) for k in train)
    delay = sum(
        sum(h["predicted_delay_seconds"] for h in jobs[k].get("rescale_delay_history", []))
        for k in train
    )
    makespan = max((j.get("completion_time") or 0) for j in jobs.values())
    row = {
        "run": os.path.basename(run_dir.rstrip("/")),
        "train_mean": tv.mean(),
        "train_p50": np.percentile(tv, 50),
        "train_p95": np.percentile(tv, 95),
        "train_max": tv.max(),
        "infer_mean": infer.mean(),
        "infer_p95": np.percentile(infer, 95),
        "restarts": restarts,
        "rescale_delay_s": delay,
        "makespan_h": makespan / 3600.0,
    }
    imagenet = []
    for k in sorted(train):
        if "imagenet" in k:
            imagenet.append({
                "run": row["run"], "job": k, "jct": train[k],
                "restarts": jobs[k].get("num_restarts") or 0,
                "avg_gpus": avg_gpus(jobs[k]),
            })
    row["imagenet_total_jct"] = sum(r["jct"] for r in imagenet)
    return row, imagenet, jcts


def main(dirs):
    rows, ims, all_jcts = [], [], []
    for d in dirs:
        row, im, jcts = summarize(d)
        rows.append(row)
        ims.extend(im)
        all_jcts.append(jcts)
    base = all_jcts[0]
    for row, jcts in zip(rows, all_jcts):
        row["jobs_differing_vs_first"] = sum(1 for k in base if base[k] != jcts.get(k))

    b = rows[0]
    print("| Run | Train mean (s) | P50 | P95 | Max | Infer mean (s) | Restarts | Rescale delay (s) | ImageNet total JCT | Makespan (h) | Jobs ≠ first |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        def pct(key):
            return "" if r is b else " (%+.1f%%)" % (100.0 * (r[key] - b[key]) / b[key])
        print("| %s | %.0f%s | %.0f | %.0f%s | %.0f | %.2f | %d%s | %.0f%s | %.0f%s | %.2f | %d |" % (
            r["run"], r["train_mean"], pct("train_mean"), r["train_p50"],
            r["train_p95"], pct("train_p95"), r["train_max"], r["infer_mean"],
            r["restarts"], pct("restarts"), r["rescale_delay_s"], pct("rescale_delay_s"),
            r["imagenet_total_jct"], pct("imagenet_total_jct"), r["makespan_h"],
            r["jobs_differing_vs_first"]))
    print()
    print("| Run | Job | JCT (s) | Restarts | Avg GPUs |")
    print("|---|---|---:|---:|---:|")
    for r in ims:
        print("| %s | %s | %.0f | %d | %.2f |" % (r["run"], r["job"], r["jct"], r["restarts"], r["avg_gpus"]))

    with open(os.path.join(HERE, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(HERE, "imagenet.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ims[0].keys()))
        w.writeheader()
        w.writerows(ims)


if __name__ == "__main__":
    main(sys.argv[1:])
