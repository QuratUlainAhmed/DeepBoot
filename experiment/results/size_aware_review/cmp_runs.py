import json, os, sys, numpy as np
P = os.path.expanduser
def load(d):
    s = json.load(open(P(d + "/summary.json")))["jcts"]
    jobs = {j["name"]: j for j in json.loads(open(P(d + "/jobinfo.log")).readline())["submitted_jobs"]}
    return s, jobs
print("%-12s %8s %8s %8s %8s | %9s | %s" % ("run", "mean", "p95", "max", "inf_mean", "restarts", "ImageNet JCT (restarts) per job"))
for d in sys.argv[1:]:
    s, jobs = load(d)
    tr = {k: v for k, v in s.items() if "infer" not in k}
    inf = [v for k, v in s.items() if "infer" in k]
    rs = sum((jobs[k].get("num_restarts") or 0) for k in tr)
    im = " ".join("%d(%d)" % (tr[k], jobs[k].get("num_restarts") or 0) for k in sorted(tr) if "imagenet" in k)
    v = np.array(list(tr.values()), float)
    print("%-12s %8.0f %8.0f %8.0f %8.2f | %9d | %s" % (os.path.basename(d.rstrip("/")), v.mean(), np.percentile(v, 95), v.max(), np.mean(inf) if inf else float("nan"), rs, im))
