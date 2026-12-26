"""Lemma D.3: exact KL divergence between moment-matched Bernoulli mixtures against the bound in the proof."""
import numpy as np
from math import comb,log
from scipy.optimize import linprog
from scipy.stats import binom
def priors(k,M=201):
    x=np.linspace(-1,1,M); n=M
    # maximise E2|x|-E1|x| with equal moments up to k, symmetric
    A=[];b=[]
    for j in range(0,k+1): 
        T=np.cos(j*np.arccos(x)); A.append(np.r_[T,-T]); b.append(0)
    A.append(np.r_[np.ones(n),np.zeros(n)]); b.append(1)
    r=linprog(np.r_[np.abs(x),-np.abs(x)],A_eq=np.array(A),b_eq=b,bounds=(0,None),method='highs'); p,q=r.x[:n],r.x[n:]
    return x,(p+p[::-1])/2,(q+q[::-1])/2,-r.fun
for k in (4,6,10,14):
    x,p,q,gap=priors(k); print('k',k,'gap*k',gap*k)
    for eps in(.2,.5):
      for Dt in (4,16):
        for n in (int(.5*Dt*(k+1)/(4*eps**2)),int(Dt*(k+1)/(8*eps**2)//2)):
            tot=0
            for N in range(n+1):
                w=binom.pmf(N,n,1/Dt)
                if w<1e-16 or N<=k: continue
                a=np.arange(N+1); c=np.array([comb(N,i) for i in a],float); L=((1+eps*x)[:,None]/2)**a*((1-eps*x)[:,None]/2)**(N-a)
                f=c*(p@L); g=c*(q@L); m=f>0; tot+=w*np.sum(f[m]*np.log(f[m]/g[m]))
            r=4*n*eps**2/(Dt*(k+1)); B=Dt*2*r**(k+1)*(1+eps**2/Dt)**n
            print('  eps',eps,'D',Dt,'n',n,'KL %.2e bound %.2e'%(Dt*tot,B),'ok' if Dt*tot<=B+1e-12 else 'VIOLATION')
