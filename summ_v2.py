import json, sys, numpy as np
from scipy import stats
se = lambda v: v.std(ddof=1) / np.sqrt(len(v))
for name in sys.argv[1:]:
    d = [json.loads(l) for l in open(f"v2_{name}.jsonl")]; print(f"== {name}  R = {len(d)}")
    for v in ["original", "edf", "bayes", "edf+bayes"]:
        g = lambda k: np.array([x[v][k] for x in d])
        print(f"  {v:10s} RMSE {g('rmse').mean():.3f} ({se(g('rmse')):.3f})  coverage {g('cover').mean():.3f} ({se(g('cover')):.3f})  width {g('width').mean():.3f} ({se(g('width')):.3f})  bias {g('bias').mean():.3f}  F1 {g('f1').mean():.3f}")
    o = lambda k: np.array([x["original"][k] for x in d])
    for v in ["edf", "bayes", "edf+bayes"]:
        g = lambda k: np.array([x[v][k] for x in d])
        print(f"  {v:10s} vs original: width change {100*(g('width').mean()/o('width').mean()-1):+.1f}% (Wilcoxon p {stats.wilcoxon(g('width')-o('width')).pvalue:.2g}), RMSE change {100*(g('rmse').mean()/o('rmse').mean()-1):+.1f}% (p {stats.wilcoxon(g('rmse')-o('rmse')).pvalue:.2g})")
