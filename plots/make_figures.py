"""Figures 1, 2, 3 and 6 of the paper. usage: make_figures.py results results/curves results/ablation (writes fig_teaser.pdf, fig_curves.pdf, fig_more.pdf, fig_analysis.pdf to the current folder)"""
import json,sys,numpy as np,matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
C,CU,AB=sys.argv[1:4]
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':8,'axes.titlesize':8.5,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':8,'pdf.fonttype':42,
 'axes.grid':True,'grid.color':'#dddddd','grid.linewidth':.6,'axes.axisbelow':True,'axes.edgecolor':'#444444','axes.linewidth':.7,'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.width':.6,'ytick.major.width':.6})
ST={'union':('#2a6fbb','MVP-Delayed','o','-'),'ada2':('#e8590c','AdaMem (ours)','s','-'),'trunc':('#2b9348','TruncMem (knows forgetting)','^','--')}
S=json.load(open(AB+'/summary.json')); K9=10**9
# ---- Figure 1
f,ax=plt.subplots(1,2,figsize=(3.3,1.75),gridspec_kw={'width_ratios':[1.08,1]})
r=np.random.default_rng(11); T=np.arange(-3,14); ref=1.6*np.sin(T/5.)+.16*T
U,w=r.random(20),r.choice([-1,0,1],20); E=[]
for e0 in (-4,-2,0,2,4):
    e=[0]*3+[e0]
    for t in range(13): e.append(int(np.clip(np.floor(.2*e[-1]+U[t])+w[t],-4,4)))
    E.append(e[:len(T)])
a=ax[0]; a.axvspan(0,10,color='#f4a261',alpha=.16,lw=0); a.plot(T,ref,color='#444',ls='--',lw=1.1)
for e,c in zip(E,plt.cm.viridis(np.linspace(.05,.85,5))): a.plot(T,ref+np.array(e),color=c,lw=1.3,marker='o',ms=2)
a.text(5,6.9,'not yet observed',ha='center',va='top',fontsize=6.8,color='#a0460a'); a.set_ylim(-5,7.3); a.set_xlim(-3,13); a.set_xticks([0,5,10]); a.set_xlabel('Steps after disturbance'); a.set_ylabel('Position',labelpad=1); a.set_title('(a) Noise is forgotten')
D=[2,4,6,8,10]
for m in ('union','ada2'):
    v=np.array([S[f'track_D{d}|{K9}|{m}'][:2] for d in D]); c,l,mk,ls=ST[m]; ax[1].plot(D,v[:,0],color=c,marker=mk,ms=3.5,lw=1.5,label=l); ax[1].fill_between(D,v[:,0]-1.96*v[:,1],v[:,0]+1.96*v[:,1],color=c,alpha=.18,lw=0)
ax[1].set_ylim(3.5,10.8); ax[1].set_xticks(D); ax[1].set_xlabel('Delay $D$'); ax[1].set_ylabel(r'Regret / $\sqrt{K}$',labelpad=1); ax[1].set_title('(b) Cost of the delay'); ax[1].legend(loc='upper left',fontsize=6.5,frameon=False,handlelength=1.4,borderaxespad=.1)
f.tight_layout(pad=.25,w_pad=.7); f.savefig('fig_teaser.pdf'); plt.close(f)
# ---- Figure 2
P=[('cur_sep8','Separation, $D=8$'),('cur_sep16','Separation, $D=16$'),('cur_rand0.0',r'Random MDP, $\rho=0$'),('cur_rand0.1',r'Random MDP, $\rho=0.1$'),('cur_rand0.5',r'Random MDP, $\rho=0.5$'),('cur_track6','Tracking, $D=6$'),('cur_track8','Tracking, $D=8$'),('cur_track10','Tracking, $D=10$')]
x=np.linspace(0,1e9,201); FIN={}
def curves(P,out):
    f,ax=plt.subplots(1,4,figsize=(6.85,1.55))
    for a,(n,t) in zip(ax,P):
        z=json.load(open(f'{CU}/{n}.json')); j=2 if 'rand' in n else 1
        for m in ('union','trunc','ada2'):
            q=[np.interp(x,[0]+[p[0] for p in e[-1]],[0]+[p[1] for p in e[-1]]) for e in z if {'adapt2':'ada2'}.get(e[j],e[j])==m]; q=np.array(q)/1e5
            mu=q.mean(0); s=1.96*q.std(0,ddof=1)/len(q)**.5; c,l,mk,ls=ST[m]; a.plot(x/1e9,mu,color=c,lw=1.5,ls=ls,label=l); a.fill_between(x/1e9,mu-s,mu+s,color=c,alpha=.2,lw=0); FIN[n,m]=(mu[-1],s[-1],len(q))
        a.set_title(t); a.set_xlim(0,1); a.set_ylim(0); a.set_xticks([0,.5,1]); a.set_xlabel(r'Episodes ($\times10^9$)')
    ax[0].set_ylabel(r'Regret ($\times10^5$)'); h,l=ax[0].get_legend_handles_labels(); o=[0,2,1]
    f.legend([h[i] for i in o],[l[i] for i in o],ncol=3,loc='upper center',frameon=False,bbox_to_anchor=(.5,1.03)); f.tight_layout(rect=(.004,0,1,.91),pad=.4,w_pad=.6); f.savefig(out); plt.close(f)
curves([P[i] for i in (1,3,4,7)],'fig_curves.pdf'); curves([P[i] for i in (0,2,5,6)],'fig_more.pdf')
# ---- Figure 3
f,ax=plt.subplots(1,4,figsize=(6.85,1.5)); R=['0.0','0.05','0.1','0.2','0.3','0.4','0.5','0.7']; a=ax[0]; xr=[float(r) for r in R]
a.axhline(1,color=ST['union'][0],lw=1.5)
for m in ('ada2','trunc'):
    v=np.array([S[f'rand_rho{r}|{K9}|{m}'][2:5] for r in R]); c,l,mk,ls=ST[m]; a.plot(xr,v[:,0],color=c,marker=mk,ms=3.5,lw=1.4,ls=ls); a.fill_between(xr,v[:,1],v[:,2],color=c,alpha=.15,lw=0)
a.set_ylim(.3,1.3); a.set_xlabel(r'Forgetting rate $\rho$'); a.set_ylabel('Relative regret'); a.set_title('(a) Forgetting rate')
a=ax[1]; z=json.load(open(C+'/certificate.json')); M=np.arange(10)
for n,c in zip([4,5,6,7,8],['#fdc38d','#fc8d59','#e8590c','#b33c06','#6b2203']): a.plot(M,np.mean(z[str(10**n)],0),color=c,marker='o',ms=2.5,lw=1.3,label=f'$10^{n}$')
a.plot(M,np.mean(z['inf'],0),color='#444',ls='--',lw=1.1,label='$P$'); a.set_yscale('log'); a.set_ylim(1e-8,3e1); a.set_yticks([1e-8,1e-6,1e-4,1e-2,1]); a.set_xticks([0,3,6,9]); a.set_xlabel('Truncation level $m$'); a.set_ylabel(r'Certificate $\bar\kappa_m$',labelpad=1); a.set_title('(b) Certificate'); a.legend(ncol=3,fontsize=6,frameon=False,loc='upper right',handlelength=1,columnspacing=.7,labelspacing=.15,borderaxespad=.1)
a=ax[2]; g={}; LG=C+'/longrun'
for f0,rn in ((C+'/tracking.json',{}),(LG+'/track_1e10.json',{}),(LG+'/first_low.json',{'ada2':'first'}),(CU+'/first_track.json',{'ada2':'first'}),(LG+'/first_1e10.json',{'ada2':'first'})):
    for e in json.load(open(f0)): g.setdefault((e[0],rn.get(e[1],e[1]),e[2]),[]).append(e[4]/e[0]**.5)
Ks=[10**i for i in range(5,11)]
for m,(c,l,mk,ls) in {'union':ST['union'],'first':('#7b5ea7','first moment','D',':'),'ada2':('#e8590c','second moment','s','-')}.items():
    b=[max((g[K,m,q] for q in (.125,.25,.5,1.,2.)),key=np.mean) for K in Ks]; mu=np.array([np.mean(q) for q in b]); s=np.array([1.96*np.std(q,ddof=1)/len(q)**.5 for q in b]); print('moment',m,np.round(mu,2)); a.plot(Ks,mu,color=c,marker=mk,ms=3.2,lw=1.4,ls=ls,label=None if m=='union' else l); a.fill_between(Ks,mu-s,mu+s,color=c,alpha=.15,lw=0)
a.set_xscale('log'); a.set_xticks([10**5,10**7,10**9]); a.minorticks_off(); a.set_ylim(4,11); a.set_xlabel('Episodes $K$'); a.set_ylabel(r'Regret / $\sqrt{K}$',labelpad=1); a.set_title('(c) Moment of certificate'); a.legend(fontsize=6.3,frameon=False,loc='upper right',borderaxespad=.1,labelspacing=.15)
z=[e for e in json.load(open(C+'/fastmem_long.json'))]; a=ax[3]; Ds=[10,20,40,80]; g={}
for e in z: g.setdefault((e[1],e[3]),[]).append(e[5]/e[0]**.5)
b=[max((g[d,q] for q in (.125,.25,.5,1.,2.)),key=np.mean) for d in Ds]; mu=np.array([np.mean(q) for q in b]); s=np.array([1.96*np.std(q,ddof=1)/len(q)**.5 for q in b]); print('long',mu,s)
a.plot(Ds,mu,color='#b5179e',marker='D',ms=3.2,lw=1.4,label='FastMem'); a.fill_between(Ds,mu-s,mu+s,color='#b5179e',alpha=.15,lw=0); a.set_xticks(Ds); a.set_ylim(0,1.6*mu.max()); a.set_xlabel('Delay $D$'); a.set_ylabel(r'Regret / $\sqrt{K}$',labelpad=1); a.set_title('(d) Long delays'); a.legend(fontsize=6.5,frameon=False,loc='upper right')
f.tight_layout(pad=.3,w_pad=.5); f.savefig('fig_analysis.pdf')
