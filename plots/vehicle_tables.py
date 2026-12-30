"""Tables of the remote driving task (Appendix J.7) as plain text. usage: vehicle_tables.py results"""
import json,sys,numpy as np
C=sys.argv[1]; B=np.random.default_rng(0)
for k in ('1e7','1e8','fast_1e7','fast_1e8'):
    R=json.load(open(f'{C}/vehicle_{k}.json')); K=R[0][2]; GR=sorted({r[3] for r in R}); SD=sorted({r[1] for r in R}); d={(r[0],r[3],r[1]):r[4]/K**.5 for r in R}
    X={m:np.array([[d[m,l,s] for s in SD] for l in GR]) for m in dict.fromkeys(r[0] for r in R)}
    print(f'K={k}, gaps {GR}, {len(SD)} seeds; mean regret/sqrt(K) (standard error) per gap; largest mean; ratio to MVP-Delayed with paired bootstrap 95% interval; ms per update')
    for m,x in X.items():
        f=lambda i:x[:,i].mean(1).max()/X['union'][:,i].mean(1).max(); n=len(SD); q=np.quantile([f(B.integers(0,n,n)) for _ in range(10000)],[.025,.975]); w=x.mean(1).argmax()
        print(f'  {m:6s}',' '.join(f'{a:6.2f} ({b:.2f})' for a,b in zip(x.mean(1),x.std(1,ddof=1)/n**.5)),f'| {x[w].mean():.2f} ({x[w].std(ddof=1)/n**.5:.2f}) | {f(np.arange(n)):.2f} [{q[0]:.2f}, {q[1]:.2f}] | {np.mean([r[6] for r in R if r[0]==m]):.0f}')
