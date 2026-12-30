"""Exp 4. Full AdaMem (all truncation levels, on-policy certificate) on random MDPs with uniform forgetting.
Methods: union  = MVP-Delayed bonus; ada1 = AdaMem, first-moment certificate E[d]; ada2 = AdaMem, second-moment certificate E[d^2];
         trunc = TruncMem (knows rho).  Episodes between policy updates are simulated exactly through multinomial counts.
usage: random_mdp.py out.json seeds rho[,rho] methods [first seed]"""
import numpy as np, sys, json, time
from multiprocessing import Pool
S,A,D,H=12,2,8,16; B=S; C1,C2,IOTA,CB=1.0,.05,1.0,.5; LN=np.log(A); LD=D*LN+IOTA; NQ=A**D; GROW=.15
Lm=np.array([m*LN+IOTA for m in range(D+1)])
def env(rho,g,seed):
    z=np.random.default_rng(seed+9); r=np.zeros((S,A)); r[:S//2]=1; Q=np.zeros((S,A,S))
    for a in range(A): Q[np.arange(S),a,z.permutation(S)]=1
    sg=1 if z.integers(2) else -1
    mu=np.stack([np.r_[np.full(S//2,1+s*g),np.full(S//2,1-s*g)]/S for s in (sg,-sg)])
    return rho*Q+(1-rho)*mu[None],r
def couple(P):
    """upper bounds dt_m(x,y;w)>=d_m under P: keep the overlap together, couple the rest independently. list over m of [A^m,S,S]"""
    X=P.transpose(1,0,2); ov=np.minimum(X[:,:,None],X[:,None]); rx=X[:,:,None]-ov; ry=X[:,None]-ov; ms=np.maximum(rx.sum(-1),1e-300)
    d=[(1-np.eye(S))[None]]
    for m in range(D-1): d.append(np.einsum('axyi,wij,axyj->awxy',rx,d[-1],ry,optimize=True).__truediv__(ms[:,None]).reshape(-1,S,S))
    return d
def cert(Ph,N,power):
    """kb[m][s,a,w], w=y_{1:m}"""
    be=np.where(N>0,np.minimum(1,CB*np.sqrt(B*IOTA/np.maximum(N,1))),1); d=couple(Ph); e=np.zeros((1,S)); out=[]
    for m in range(D):
        if m: e=np.minimum(1,be.T[:,None]+np.einsum('asi,wi->aws',Ph.transpose(1,0,2),e)).reshape(-1,S)
        t=np.minimum(1,d[m]+e[:,:,None]+e[:,None])**power
        out.append(np.minimum(1,np.einsum('sai,wij,saj->saw',Ph,t,Ph,optimize=True)))
    return out
def plan(P,r,bonus=None):
    V=np.zeros((S,NQ)); pol=np.zeros((H+1,S,NQ),np.int64)
    for h in range(H,0,-1):
        PP=P.reshape(S*A,S); q=PP@V
        if bonus is not None: q=q+bonus(np.maximum(PP@V**2-q**2,0),h)
        q=np.minimum(q+r.reshape(-1,1),H).reshape(S,A,NQ//A,A); pol[h]=q.argmax(-1).reshape(S,NQ); V=q.max(-1).reshape(S,NQ)
    return V,pol
IDX=np.arange(NQ); Q1=IDX//(NQ//A)
def evaluate(P,r,pol,q0):
    V=np.zeros((S,NQ))
    for h in range(H,0,-1):
        nq=(IDX%(NQ//A))*A+pol[h]; V=r[:,Q1]+np.stack([(P[s][Q1]*V[:,nq[s]].T).sum(1) for s in range(S)])
    return V[0,q0]
def run(a):
    K,rho,me,lam,seed=a; g=min(.9,lam*np.sqrt(S*A*LD/(K*H))); P,r=env(rho,g,seed); rng=np.random.default_rng(seed)
    Pc=P/P.sum(-1,keepdims=True); N=np.zeros((S,A)); M=np.zeros((S,A,S)); Vst=plan(P,r)[0][0].max(); k=0; reg=0; tau=min(H,1/(1-rho)); lev=None
    while k<K:
        Ph=np.where(N[:,:,None]>0,M/np.maximum(N,1)[:,:,None],1/S); n=np.maximum(N,1).reshape(-1,1); un=(N.reshape(-1)==0)
        if me in('ada1','ada2'): tails=[C1*H*np.sqrt(np.repeat(x.reshape(S*A,-1),NQ//x.shape[-1],1)*LD/n)+C2*H*LD/n for x in cert(Ph,N,int(me[-1]))]
        elif me=='trunc': tails=[np.full((S*A,NQ),1.)*min(H,tau*rho**m)*C1*np.sqrt(LD/n)+C2*H*LD/n for m in range(D)]
        cnt=np.zeros(D+1)
        def bonus(v,h):
            L=min(LD,B*IOTA); b=np.maximum(C1*np.sqrt(v*L/n),C2*H*L/n); b0=b
            if me!='union':
                for m in range(D):
                    c=np.maximum(C1*np.sqrt(v*Lm[m]/n),C2*H*Lm[m]/n)+(tails[m] if h+m<H else C2*H*LD/n); b=np.minimum(b,c)
            cnt[0]+=(b<b0*(1-1e-9)).mean()/H
            b[un]=H; return b
        V,pol=plan(Ph,r,bonus); q0=int(V[0].argmax()); gap=Vst-evaluate(P,r,pol,q0); m=int(min(K-k,max(1,GROW*k)))
        occ=np.zeros((S,NQ),np.int64); occ[0,q0]=m
        for h in range(1,H+1):
            s,q=np.nonzero(occ); c=rng.multinomial(occ[s,q],Pc[s,Q1[q]]); np.add.at(M,(s,Q1[q]),c)
            nq=(q%(NQ//A))*A+pol[h][s,q]; occ=np.zeros((S,NQ),np.int64); np.add.at(occ.T,nq,c)
        N=M.sum(-1); reg+=gap*m; k+=m
    return K,rho,me,lam,seed,float(reg),float(cnt[0])
def table(res):
    for rho in sorted({x[1] for x in res}):
        Ks=sorted({x[0] for x in res}); print('rho',rho,'K',['%.0e'%K for K in Ks],'worst-gap mean regret/sqrt(K) (s.e.); share of entries where truncation wins')
        for me in ('union','ada1','ada2','trunc'):
            o=[]
            for K in Ks:
                g={}
                for x in res:
                    if x[0]==K and x[1]==rho and x[2]==me: g.setdefault(x[3],[]).append((x[5]/K**.5,x[6]))
                if g:
                    l=max(g,key=lambda l:np.mean([z[0] for z in g[l]])); z=np.array(g[l]); o.append(f"{z[:,0].mean():.2f}({z[:,0].std(ddof=1)/len(z)**.5:.2f}) g{l} {np.mean([y[1] for v in g.values() for y in v]):.2f}")
            if o: print(' ',me,o)
if __name__=="__main__":
    out,ns,rhos,mes=sys.argv[1],int(sys.argv[2]),[float(x) for x in sys.argv[3].split(',')],sys.argv[4].split(',')
    Ks=[10**i for i in range(5,10)]; G=(.125,.25,.5,1.,2.); S0=int(sys.argv[5]) if len(sys.argv)>5 else 100
    jobs=[(K,rho,me,l,s) for K in Ks[::-1] for rho in rhos for me in mes for l in G for s in range(S0,S0+ns)]
    t=time.time()
    with Pool(4) as p: res=p.map(run,jobs,chunksize=1)
    json.dump(res,open(out,'w')); print('sec',round(time.time()-t)); table(res)
