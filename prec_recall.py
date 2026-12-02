import json, sys, numpy as np
from aslmi_sim import generate, aslmi
BASE = dict(n=200, p=200, q=5, s=5, rho=0.5, rate=0.2, mech="MAR", snr=2, ftype="mixed")
c = float(sys.argv[1]); out = []
for r in range(10):
    seed = 1000 + r
    D, Mask, truth, active = generate(rng=np.random.default_rng(seed), **BASE)
    outs, sels = aslmi(D, Mask, 5, 4, rng=np.random.default_rng(seed + 7), ridge=0.01, c=c)
    P, Rc, F, N, FP = [], [], [], [], []
    for sl in sels:
        for j in range(5):
            S, A = sl.get(j, set()), active[j]; tp = len(S & A)
            pr = tp / len(S) if S else 0.0; rc = tp / len(A)
            P.append(pr); Rc.append(rc); F.append(0 if tp == 0 else 2 * pr * rc / (pr + rc)); N.append(len(S)); FP.append(len(S) - tp)
    out.append(dict(rep=r, precision=np.mean(P), recall=np.mean(Rc), f1=np.mean(F), n_selected=np.mean(N), false_pos=np.mean(FP)))
json.dump(out, open(f"prec_recall_c{c}.json", "w"))
