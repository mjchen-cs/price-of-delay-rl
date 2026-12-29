"""Tables 8 and 18 to 21 of the paper as plain text. usage: fastmem_tables.py results"""
import json,sys,numpy as np
C=sys.argv[1]; G=(.125,.25,.5,1.,2.)
def load(files,key):
    g={}
    for f in files:
        for e in json.load(open(f'{C}/{f}')): g.setdefault(key(e),[]).append(e[-1 if 'fastmem' in f else 4]/e[0]**.5)
    return g
ms=lambda v:f'{np.mean(v):.2f} ({np.std(v,ddof=1)/len(v)**.5:.2f})'
f=load(['longrun/first_low.json','curves/first_track.json','longrun/first_1e10.json'],lambda e:(e[0],e[2])); print('Table 8: first moment, tracking. columns K=1e5..1e10')
for l in G: print(l,' '.join(ms(f[10**k,l]) for k in range(5,11)))
g=load(['fastmem_exact.json'],lambda e:(e[0],e[1],e[2])); w=lambda K,m:ms(max((g[K,m,l] for l in G),key=np.mean))
print('Table 18: FastMem, D=10. m=3, K=1e5..1e9:',' '.join(w(10**k,3) for k in range(5,10))); print('K=1e9, m=1,2,3,4,6:',' '.join(w(10**9,m) for m in (1,2,3,4,6)))
h=load(['fastmem_long.json'],lambda e:(e[1],e[3])); print('Table 19: long delays, H=100. columns: gaps',G)
for D in (10,20,40,80): print(D,' '.join(ms(h[D,l]) for l in G))
print('Table 20: milliseconds per policy update'); print({k:round(1000*v,2) for k,v in json.load(open(C+'/fastmem_time.json')).items()})
from collections import Counter
a={}
for t,K,m,l,s,reg,mf,path in json.load(open(C+'/fastmem_adaptive.json')): a.setdefault((t,K,m),{}).setdefault(l,[]).append((reg/K**.5,mf))
print('Table 21: FastMem with the doubling rule (m=0) and fixed m; final values of m')
for k in sorted(a): print(*k,ms(max(([x[0] for x in v] for v in a[k].values()),key=np.mean)),dict(Counter(x[1] for v in a[k].values() for x in v)))
