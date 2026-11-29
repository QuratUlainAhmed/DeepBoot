# Size-aware scheduling review (small.csv)

- Feature off equals unmodified main on all 3,360 jobs; the feature has no effect on pure_train.
- Feature on (strength 0.5 to 4.0): training P95 5% to 14% lower, inference unchanged, total restarts not reduced.
- imagenet-157 finishes about 22% later with about 20% fewer average GPUs; imagenet-156 restarts less.
- E08 saved results do not reproduce here (241 of 3,360 jobs differ, identical to unmodified main).
- middle.csv runs were not completed. Single deterministic trace, one run per setting.

Scripts (run with the pollux env's python):
- cmp_runs.py <run dirs...>: mean/P95/max, restarts and ImageNet JCT per run
- job157.py <run dirs...>: GPU usage of imagenet-156/157

Run outputs (summary.json, jobinfo.log) are not committed. Full write-up: team doc.
