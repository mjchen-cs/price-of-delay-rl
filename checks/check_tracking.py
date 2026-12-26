"""Tracking task: contraction, residual memory, coupling bound against exact LP values."""
import os,sys; sys.path[:0]=[os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','experiments')]
import numpy as np,time,tracking as T
P=T.env(.2,1); assert np.allclose(P.sum(-1),1)
# W1 contraction in |e-e'| (1-D: sum |CDF diff|) and total-variation contraction inside a segment
w=[np.abs(np.cumsum(P[g,x,a]-P[g,y,a])).sum()/abs(x-y) for g in range(T.G) for a in range(T.A) for x in range(T.E) for y in range(x)]; print('W1 contraction',max(w),'(RHO',T.RHO,')')
print('TV same segment',max(.5*np.abs(P[g,x,a]-P[g,y,a]).sum() for g in range(T.G) for a in range(2) for x in range(T.E) for y in range(x)),' different segments: 1')
k=T.cert(P,np.zeros((T.G,T.E,T.A)),True); print('kappa_m max',[float(k[m,...,:2**m].max().round(9)) for m in range(8)],'bound',[(8*T.RHO**m)**2 for m in range(8)])
# brute force: coupling bound against the exact LP value for short words
from scipy.optimize import linprog
def ot(p,q,c):
    n=T.E; A=np.zeros((2*n,n*n))
    for i in range(n): A[i,i*n:(i+1)*n]=1; A[n+i,i::n]=1
    return linprog(c.ravel(),A_eq=A,b_eq=np.r_[p,q/q.sum()*p.sum()]).fun
for word in[(0,1),(1,1,0)]:
    g0=1; d=1-np.eye(T.E)
    for j in range(len(word)-1,-1,-1): d=np.array([[ot(P[(g0+j)%4,x,word[j]],P[(g0+j)%4,y,word[j]],d) if x!=y else 0 for y in range(T.E)] for x in range(T.E)])
    m=len(word); wi=int(''.join(map(str,word)),2); ex=np.einsum('xi,ij,xj->x',P[0,:,0],d**2,P[0,:,0]); print(word,'exact kappa',ex.max().round(8),'ours',k[m,0,:,0,wi].max().round(8))
for me in('union','ada2','trunc'):
    T.run((10**4,me,1.,0)); t=time.time(); print(me,T.run((10**9,me,1.,0)),round(time.time()-t,1))
