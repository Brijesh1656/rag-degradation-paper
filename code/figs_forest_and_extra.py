import json, numpy as np, collections
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
D=json.load(open('../logs.json')); R=json.load(open('results.json'))
BLUE,RED,AMBER,GREEN,GRAY="#378ADD","#E24B4A","#EF9F27","#1D9E75","#666666"
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.25,"figure.dpi":200})
pt=R['per_turn']
# Fig 1 context growth (turns 1-4; turn 5 n=3 omitted from plot)
fig,ax=plt.subplots(figsize=(3.2,2.4)); T=[r[0] for r in pt[:4]]; m=np.array([r[4] for r in pt[:4]]); s=np.array([r[5] for r in pt[:4]]); n=np.array([r[1] for r in pt[:4]])
ax.errorbar(T,m,yerr=1.96*s/np.sqrt(n),color=BLUE,marker='o',mfc='white',capsize=3)
for t,v in zip(T,m): ax.annotate(f"{v:.0f}",(t,v),textcoords="offset points",xytext=(0,6),ha='center',fontsize=7,color=BLUE)
ax.set_xticks(T); ax.set_xlabel("Reasoning turn"); ax.set_ylabel("Mean context tokens"); fig.tight_layout(); fig.savefig('../figure1.png'); plt.close()
# Fig 2 similarity by turn, tier-1 turns only? use all 550 as in table; 95% CI
fig,ax=plt.subplots(figsize=(3.2,2.4)); m=np.array([r[2] for r in pt[:4]]); s=np.array([r[3] for r in pt[:4]])
ax.errorbar(T,m,yerr=1.96*s/np.sqrt(n),color=RED,marker='o',mfc='white',capsize=3)
for t,v in zip(T,m): ax.annotate(f"{v:.3f}",(t,v),textcoords="offset points",xytext=(0,6),ha='center',fontsize=7,color=RED)
ax.set_xticks(T); ax.set_xlabel("Reasoning turn"); ax.set_ylabel("Mean top-chunk TF-IDF cosine"); ax.set_ylim(0.28,0.345); fig.tight_layout(); fig.savefig('../figure2.png'); plt.close()
# Fig 3 scatter + binned means
T1=[x for x in D if x['retrievalTier']==1]; ctx=np.array([x['contextTokenCount'] for x in T1],float); sim=np.array([x['similarityScore'] for x in T1]); trn=np.array([x['turnNumber'] for x in T1])
fig,ax=plt.subplots(figsize=(3.2,2.5)); ax.scatter(ctx,sim,s=7,color=GREEN,alpha=.35,edgecolors='none')
q=np.quantile(ctx,np.linspace(0,1,9)); bx=[];by=[];be=[]
for a,b in zip(q[:-1],q[1:]):
    mk=(ctx>=a)&(ctx<=b); bx.append(ctx[mk].mean()); by.append(sim[mk].mean()); be.append(1.96*sim[mk].std(ddof=1)/np.sqrt(mk.sum()))
ax.errorbar(bx,by,yerr=be,color=RED,marker='s',ms=3.5,capsize=2,lw=1.2,label="binned mean (95% CI)")
z=np.polyfit(ctx,sim,1); xs=np.linspace(ctx.min(),ctx.max(),50); ax.plot(xs,np.polyval(z,xs),'--',color=GRAY,lw=1,label=f"OLS, $r$={R['pearson'][0]:.2f}")
ax.set_xlabel("Context tokens"); ax.set_ylabel("Top-chunk TF-IDF cosine"); ax.legend(frameon=False,fontsize=7,loc='upper right'); fig.tight_layout(); fig.savefig('../figure3.png'); plt.close()
# Fig 4 forest: coefficient of context per +1000 tokens
from scipy import stats as st
rows=[]
def add(lbl,b,lo,hi): rows.append((lbl,b*1000,lo*1000,hi*1000))
c=R['reg_ctx']['ctx']; add("Context only",c['b'],*c['ci'])
c=R['reg_ctx_turn']['ctx']; add("+ turn",c['b'],*c['ci'])
c=R['reg_ctx_turn_ql']['ctx']; add("+ turn + sub-query length",c['b'],*c['ci'])
p=R['reg_with_problemtype']; se=abs(p['ctx_b']/p['ctx_t']); tq=st.t.ppf(.975,149); add("+ turn + length + problem type",p['ctx_b'],p['ctx_b']-tq*se,p['ctx_b']+tq*se)
f=R['fe_ctx']; add("Within-session: context only",f['b'][0],*f['ci'][0])
f=R['fe_ctx_turn']; add("Within-session: context + turn",f['b'][0],*f['ci'][0])
fig,ax=plt.subplots(figsize=(3.3,2.5)); ys=np.arange(len(rows))[::-1]
for y,(l,b,lo,hi) in zip(ys,rows):
    col=BLUE if not l.startswith("Within") else AMBER
    ax.errorbar(b,y,xerr=[[b-lo],[hi-b]],fmt='o',color=col,capsize=3,ms=4)
ax.axvline(0,color=GRAY,lw=.8); ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows],fontsize=7); ax.grid(axis='y',alpha=0)
ax.set_xticks([-0.06,-0.03,0,0.03]); ax.set_xlabel("Change in cosine per +1,000 tokens",fontsize=8); fig.tight_layout(); fig.savefig('../figure4.png'); plt.close()
print(rows)
