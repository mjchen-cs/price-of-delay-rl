"""Example B.2 and Lemma B.1: coupling distance, monotonicity, total variation, triangle inequality."""
import numpy as np
from scipy.optimize import linprog
def ot(p,q,c):
    n=len(p);A=[];b=[]
    for i in range(n): r=np.zeros((n,n));r[i]=1;A.append(r.ravel());b.append(p[i]);r=np.zeros((n,n));r[:,i]=1;A.append(r.ravel());b.append(q[i])
    return linprog(c.ravel(),A_eq=np.array(A),b_eq=b,bounds=(0,None),method='highs').fun
def d(P,w):
    n=P.shape[1]
    if not w: return 1-np.eye(n)
    c=d(P,w[1:]); return np.array([[0 if x==y else ot(P[w[0],x],P[w[0],y],c) for y in range(n)] for x in range(n)])
P=np.zeros((1,7,7)) # x y c u v p q
P[0,0,2]=1;P[0,1,3]=P[0,1,4]=.5;P[0,2,5]=P[0,2,6]=.5;P[0,3,5]=1;P[0,4,6]=1;P[0,5,5]=1;P[0,6,6]=1
print('example d2',d(P,(0,0))[0,1],'TV',abs(np.linalg.matrix_power(P[0],2)[0]-np.linalg.matrix_power(P[0],2)[1]).sum()/2)
r=np.random.default_rng(0);bad=0
for _ in range(20):
    P=r.dirichlet(np.ones(4)*.3,(2,4)); w=tuple(r.integers(2,size=4)); prev=d(P,()); M=np.eye(4)
    for m in range(1,5):
        c=d(P,w[:m]); M=M@P[w[m-1]]; tv=np.abs(M[:,None]-M[None]).sum(-1)/2
        bad+=(c>prev+1e-8).any()+(tv>c+1e-8).any()+any((c[i,k]>c[i,j]+c[j,k]+1e-8) for i in range(4) for j in range(4) for k in range(4)); prev=c
print('violations',bad)
