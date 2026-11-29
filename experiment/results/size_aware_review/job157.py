import json, os, sys
P = os.path.expanduser
for d in sys.argv[1:]:
    jobs = {j["name"]: j for j in json.loads(open(P(d + "/jobinfo.log")).readline())["submitted_jobs"]}
    for name in ("imagenet-157", "imagenet-156"):
        j = jobs[name]; h = j["placement_update_history"]
        end = j.get("completion_time") or h[-1][0]
        cur, tp, area, zero_t, zero_ev = 0, j["submission_time"], 0.0, 0.0, 0
        for t, p, n in h:
            area += cur * (t - tp)
            if cur == 0: zero_t += t - tp
            if sum(n) == 0: zero_ev += 1
            cur, tp = sum(n), t
        area += cur * (end - tp)
        span = end - j["submission_time"]
        print("%-10s %-13s events %4d | to-zero preemptions %4d | secs with 0 GPUs %6.0f | avg GPUs %.2f"
              % (os.path.basename(d), name, len(h), zero_ev, zero_t, area / span))
