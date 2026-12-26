"""Figure 5 of the paper. usage: make_figure5.py results (writes fig.pdf to the current folder)"""
import json,sys,numpy as np,matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#999','pdf.fonttype':42,'text.color':'#191919','xtick.color':'#555','ytick.color':'#555'})
sty={'union':('#257de0','o','MVP-Delayed'),'adapt2':('#f47230','s','AdaMem'),'trunc':('#00b894','^','TruncMem')}
f,ax=plt.subplots(2,2,figsize=(6.75,3.9)); ax=ax.ravel()
def draw(z,keys,methods,norm,axis,off,shift=None):
    for m in methods:
        mu,se=[],[]
        for x in keys:
            g={}
            for e in z:
                if e[0]==x and e[1]==m: g.setdefault(e[2],[]).append(e[4]/norm(x))
            b=max(g.values(),key=np.mean); mu.append(np.mean(b)); se.append(np.std(b,ddof=1)/len(b)**.5)
        c,mk,l=sty[m]; xs=[x*(shift or {}).get(m,1) for x in keys]
        axis.errorbar(xs,mu,yerr=se,color=c,marker=mk,ms=5,lw=1.7,capsize=2,elinewidth=.9,label=l,mec='white',mew=.6)
        axis.annotate(l,(xs[-1],mu[-1]),xytext=(8,off[m]),textcoords='offset points',va='center',fontsize=8)
z=json.load(open(sys.argv[1]+'/separation.json')); D=[1,2,4,8,16,32]
draw(z,D,['union','trunc'],lambda x:1,ax[0],{'union':0,'trunc':0})
ax[0].set_xscale('log',base=2); ax[0].set_yscale('log'); ax[0].minorticks_off(); ax[0].set_xticks(D,D); ax[0].set_yticks([300,1000,3000],['300','1000','3000'])
ax[0].set_xlabel('Delay $D$'); ax[0].set_ylabel('Regret'); ax[0].set_title('(a) Separation, varying $D$',fontsize=8.5,loc='left')
z=json.load(open(sys.argv[1]+'/separation_adaptive.json')); K=[10**i for i in range(5,10)]
draw(z,K,['union','adapt2','trunc'],lambda x:x**.5,ax[1],{'union':0,'adapt2':4,'trunc':-5},{'trunc':1.12,'adapt2':.94})
ax[1].set_xscale('log'); ax[1].minorticks_off(); ax[1].set_xticks(K); ax[1].set_ylim(0,4.6)
ax[1].set_xlabel('Episodes $K$'); ax[1].set_ylabel(r'Regret / $\sqrt{K}$'); ax[1].set_title('(b) Separation, $D=16$',fontsize=8.5,loc='left')
z=[[x[0],{'ada2':'adapt2'}.get(x[2],x[2]),x[3],x[4],x[5]] for x in json.load(open(sys.argv[1]+'/random_mdp_rho01.json'))]
draw(z,K,['union','adapt2','trunc'],lambda x:x**.5,ax[2],{'union':0,'adapt2':2,'trunc':-3},{'trunc':1.12,'adapt2':.94})
ax[2].set_xscale('log'); ax[2].minorticks_off(); ax[2].set_xticks(K); ax[2].set_ylim(0,3.6)
ax[2].set_xlabel('Episodes $K$'); ax[2].set_ylabel(r'Regret / $\sqrt{K}$'); ax[2].set_title(r'(c) Random MDPs, $\rho=0.1$',fontsize=8.5,loc='left')
z=[[x[0],{'ada2':'adapt2'}.get(x[1],x[1]),x[2],x[3],x[4]] for x in json.load(open(sys.argv[1]+'/tracking.json'))]
draw(z,K,['union','adapt2','trunc'],lambda x:x**.5,ax[3],{'union':0,'adapt2':4,'trunc':-4},{'trunc':1.12,'adapt2':.94})
ax[3].set_xscale('log'); ax[3].minorticks_off(); ax[3].set_xticks(K); ax[3].set_ylim(0,10.5)
ax[3].set_xlabel('Episodes $K$'); ax[3].set_ylabel(r'Regret / $\sqrt{K}$'); ax[3].set_title('(d) Remote tracking',fontsize=8.5,loc='left')
for a in ax: a.grid(axis='y',color='#e6e6e6',lw=.6); a.set_axisbelow(True)
h,l=ax[1].get_legend_handles_labels(); f.legend(h,l,ncol=3,loc='lower center',frameon=False,bbox_to_anchor=(.5,-.02)); f.tight_layout(rect=(0,.045,1,1),w_pad=1.5); f.savefig('fig.pdf')
