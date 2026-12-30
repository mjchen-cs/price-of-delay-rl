"""Tables of the OpenMem experiments (Appendix J.6) as plain text. usage: openmem_tables.py results"""
import json,sys,numpy as np
C=sys.argv[1]; G=(.125,.25,.5,1.,2.); B=np.random.default_rng(0)
def load(f,key=lambda e:tuple(e[:3])):
    g={}
    for e in json.load(open(f'{C}/{f}')): g.setdefault(key(e),{}).setdefault(e[3],{})[e[4]]=e[5]/e[1]**.5
    return {k:{l:np.array([v[s] for s in sorted(v)]) for l,v in d.items()} for k,d in g.items()}
def ms(v): return f'{v.mean():.2f} ({v.std(ddof=1)/len(v)**.5:.2f})'
def worst(d): return max(d.values(),key=np.mean)
def ratio(a,b):
    """ratio of worst-case means, paired bootstrap over seeds (the grid maximum is taken again in every resample)"""
    ls=sorted(a); X=np.stack([a[l] for l in ls]); Y=np.stack([b[l] for l in ls]); f=lambda i:X[:,i].mean(1).max()/Y[:,i].mean(1).max(); n=X.shape[1]
    q=np.quantile([f(B.integers(0,n,n)) for _ in range(10000)],[.025,.975]); return f'{f(np.arange(n)):.2f} [{q[0]:.2f}, {q[1]:.2f}]'
o=load('openmem.json'); c=load('openmem_c2.json')
def other(f,m,i,s): # K, method, gap, seed, regret
    d={}
    for e in json.load(open(f'{C}/{f}')):
        if e[i[0]]==m and (s is None or e[1]==s): d.setdefault(e[0],{}).setdefault(e[i[1]],{})[e[i[2]]]=e[i[3]]/e[0]**.5
    return {k:{l:np.array([v[x] for x in sorted(v)]) for l,v in g.items()} for k,g in d.items()}
R=[('separation',1,'separation_adaptive.json','adapt2',(1,2,3,4),None),('random',8,'random_mdp_rho01.json','ada2',(2,3,4,5),.1),('tracking',10,'tracking.json','ada2',(1,2,3,4),None)]
for t,m,f,ada,i,s in R:
    A,U=other(f,ada,i,s),other(f,'union',i,s)
    for K in (10**7,10**8,10**9): print(t,f'm={m} K={K:.0e}: OpenMem',ms(worst(o[t,K,m])),'| to AdaMem',ratio(o[t,K,m],A[K]),'| to MVP-Delayed',ratio(o[t,K,m],U[K]),'| AdaMem',ms(worst(A[K])))
    print('   c2=.05, K=1e9',ms(worst(c[t,10**9,m])))
print('tracking, K=1e9, m=1,2,3,4,6,10:',' '.join(ms(worst(o['tracking',10**9,m])) for m in (1,2,3,4,6,10)))
for m in (3,6): print(f'long, H=100, m={m}, gaps {G}:',' '.join(ms(o['long',10**9,m][l]) for l in G))
for m in (2,4,8): print(f'persistent, m={m}, K=1e5,1e6,1e7:',' '.join(ms(worst(o['persistent',10**k,m])) for k in (5,6,7)))
print('--- OpenMem that chooses m (Algorithm 4)')
q=load('openmem_auto.json'); q2=load('openmem_auto_c2.json'); us={}
for e in json.load(open(f'{C}/openmem_auto.json')):
    for a,b in e[7].items(): us.setdefault((e[0],e[1]),{}).setdefault(int(a),[]).append(b)
for t,m,f,ada,i,s in R:
    A,U=other(f,ada,i,s),other(f,'union',i,s)
    for K in (10**7,10**8,10**9):
        k=(t,K,0); n=sum(len(v) for v in q[k].values()); top=sorted(((sum(v)/n,a) for a,v in us[t,K].items()),reverse=True)[:2]
        print(t,f'K={K:.0e}:',ms(worst(q[k])),'| to AdaMem',ratio(q[k],A[K]),'| to MVP-Delayed',ratio(q[k],U[K]),'| to OpenMem with given m',ratio(q[k],o[t,K,m]),'| m (share of episodes)',[(a,round(x,4)) for x,a in top],'| event bonus .01:',ms(worst(q2[k])))
for K in (10**5,10**6,10**7): print(f'persistent K={K:.0e}: OpenMem',ms(worst(q['persistent',K,0])),'| AdaMem',ms(worst(q['persistent-ada',K,0])),'| share of episodes with AdaMem',round(sum(us['persistent',K][0])/150,4))
