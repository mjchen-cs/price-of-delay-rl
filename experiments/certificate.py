"""Exp 6. How the certificate approaches the residual memory on the remote tracking task. Every pair (s,a) has n samples.
Prints and saves the certificate kb_m, averaged uniformly over states, actions and queued actions, for m=0..D-1; n=inf uses the true kernel and radius 0.
usage: certificate.py out.json"""
import numpy as np, sys, json
from tracking import env,cert,G,E,A,D,IOTA,CB
GAP,SEEDS,NS=.2,range(100,110),[10**i for i in range(3,9)]
def avg(kb): return [float(kb[m][...,:A**m].mean()) for m in range(D)]
res={'inf':[avg(cert(env(GAP,s),np.zeros((G,E,A)),True)) for s in SEEDS]}
for n in NS:
    res[str(n)]=[]
    for s in SEEDS:
        P=env(GAP,s); Ph=np.random.default_rng(s).multinomial(n,P/P.sum(-1,keepdims=True))/n
        res[str(n)].append(avg(cert(Ph,np.full((G,E,A),min(1.,CB*np.sqrt(E*IOTA/n))),True)))
json.dump(res,open(sys.argv[1],'w'))
for k,v in res.items(): print(k,' '.join('%.2e'%x for x in np.mean(v,0)),'max sd %.1e'%np.std(v,0).max())
