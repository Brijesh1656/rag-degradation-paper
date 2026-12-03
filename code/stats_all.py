import json, sys, collections, math
import numpy as np
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
D=json.load(open(sys.argv[1]))
out={}
def clustered_ols(y,X,g):
    X=np.c_[np.ones(len(y)),X]; XtXi=np.linalg.inv(X.T@X); b=XtXi@X.T@y; e=y-X@b
    ids=sorted(set(g)); G=len(ids); n,k=X.shape; gi=np.array(g)
    meat=np.zeros((k,k))
    for s in ids:
        m=gi==s; u=X[m].T@e[m]; meat+=np.outer(u,u)
    V=XtXi@meat@XtXi*(G/(G-1))*((n-1)/(n-k)); se=np.sqrt(np.diag(V))
    t=b/se; p=2*stats.t.sf(np.abs(t),G-1); ci=np.c_[b-stats.t.ppf(.975,G-1)*se,b+stats.t.ppf(.975,G-1)*se]
    return b,se,t,p,ci,G
def demean(v,g):
    v=np.asarray(v,float).copy(); gi=np.array(g)
    for s in set(g):
        m=gi==s; v[m]-=v[m].mean()
    return v
out['n_turns']=len(D); out['n_sessions']=len(set(x['sessionId'] for x in D))
tiers=collections.Counter(x['retrievalTier'] for x in D); out['tiers']=dict(tiers)
T1=[x for x in D if x['retrievalTier']==1]
sim=np.array([x['similarityScore'] for x in T1]); ctx=np.array([x['contextTokenCount'] for x in T1],float); turn=np.array([x['turnNumber'] for x in T1],float)
ql=np.array([len(x['subQuery'].split()) for x in T1],float); g1=[x['sessionId'] for x in T1]
r,p=stats.pearsonr(ctx,sim); rho,prho=stats.spearmanr(ctx,sim)
out['pearson']=[r,p,len(T1)]; out['spearman']=[rho,prho]
out['r_turn_ctx']=float(np.corrcoef(turn,ctx)[0,1])
# cluster bootstrap CI for r
rng=np.random.default_rng(0); ids=sorted(set(g1)); idx=collections.defaultdict(list)
for i,s in enumerate(g1): idx[s].append(i)
bs=[]
for _ in range(2000):
    pick=[j for s in rng.choice(ids,len(ids)) for j in idx[s]]; bs.append(np.corrcoef(ctx[pick],sim[pick])[0,1])
out['r_cluster_boot_ci']=np.percentile(bs,[2.5,97.5]).tolist()
# per-turn table (all 550 turns as in original) 
rows=[]
for t in range(1,6):
    s=[x['similarityScore'] for x in D if x['turnNumber']==t]; c=[x['contextTokenCount'] for x in D if x['turnNumber']==t]
    rows.append([t,len(s),float(np.mean(s)),float(np.std(s,ddof=1)) if len(s)>1 else 0,float(np.mean(c)),float(np.std(c,ddof=1)) if len(c)>1 else 0])
out['per_turn']=rows
# decline tests
s_all=np.array([x['similarityScore'] for x in D]); t_all=np.array([x['turnNumber'] for x in D],float); g_all=[x['sessionId'] for x in D]
b,se,t,p,ci,G=clustered_ols(s_all,t_all,g_all); out['turn_slope_all']=dict(b=b[1],ci=ci[1].tolist(),p=p[1],G=G)
t1s=[x['similarityScore'] for x in D if x['turnNumber']==1]; t4s=[x['similarityScore'] for x in D if x['turnNumber']==4]
out['ind_t14']=list(stats.ttest_ind(t1s,t4s)); out['welch_t14']=list(stats.ttest_ind(t1s,t4s,equal_var=False))
by=collections.defaultdict(dict)
for x in D: by[x['sessionId']][x['turnNumber']]=x['similarityScore']
m=np.array([(v[1],v[4]) for v in by.values() if 1 in v and 4 in v]); out['matched14']=dict(n=len(m),t1=m[:,0].mean(),t4=m[:,1].mean(),paired=list(stats.ttest_rel(m[:,0],m[:,1])))
reach=[v[1] for v in by.values() if 4 in v]; no=[v[1] for v in by.values() if 4 not in v and 1 in v]
out['t1_sim_reach4']=[float(np.mean(reach)),len(reach)]; out['t1_sim_not4']=[float(np.mean(no)),len(no)]
out['t1_sel_test']=list(stats.ttest_ind(reach,no,equal_var=False))
m12=np.array([(v[1],v[2]) for v in by.values() if 1 in v and 2 in v]); out['t12_ind']=list(stats.ttest_ind(t1s,[x['similarityScore'] for x in D if x['turnNumber']==2])); out['t12_paired']=list(stats.ttest_rel(m12[:,0],m12[:,1]))
# regressions on Tier 1, clustered
def reg(name,X,Xn):
    b,se,t,p,ci,G=clustered_ols(sim,X,g1); out[name]={n:dict(b=float(b[i+1]),se=float(se[i+1]),t=float(t[i+1]),p=float(p[i+1]),ci=ci[i+1].tolist()) for i,n in enumerate(Xn)}
reg('reg_ctx',ctx[:,None],['ctx']); reg('reg_turn',turn[:,None],['turn']); reg('reg_ctx_turn',np.c_[ctx,turn],['ctx','turn']); reg('reg_ctx_turn_ql',np.c_[ctx,turn,ql],['ctx','turn','qlen'])
for nm,X in [('ctx',ctx[:,None]),('turn',turn[:,None])]:
    y=sim; X=np.c_[np.ones(len(y)),X]; bb=np.linalg.lstsq(X,y,rcond=None)[0]; e=y-X@bb; out['R2_'+nm]=float(1-e@e/((y-y.mean())@(y-y.mean())))
# partial correlation ctx|turn
def res(y,x):
    A=np.c_[np.ones(len(x)),x]; bb=np.linalg.lstsq(A,y,rcond=None)[0]; return y-A@bb
out['partial_r_ctx_given_turn']=float(np.corrcoef(res(ctx,turn),res(sim,turn))[0,1])
# problem-type fixed effects
pt=np.array([x['problemType'] for x in T1]); dummies=np.c_[[ (pt==k).astype(float) for k in sorted(set(pt))[1:] ]].T
b,se,t,p,ci,G=clustered_ols(sim,np.c_[ctx,turn,ql,dummies],g1); out['reg_with_problemtype']=dict(ctx_b=float(b[1]),ctx_t=float(t[1]),ctx_p=float(p[1]),turn_b=float(b[2]),turn_t=float(t[2]))
# within-session (session fixed effects)
sd=demean(sim,g1); cd=demean(ctx,g1); td=demean(turn,g1); qd=demean(ql,g1)
for nm,X in [('fe_ctx',cd[:,None]),('fe_turn',td[:,None]),('fe_ctx_turn',np.c_[cd,td]),('fe_ctx_turn_ql',np.c_[cd,td,qd])]:
    # clustered OLS on demeaned data without intercept effect (intercept ~0); dof approx
    b,se,t,p,ci,G=clustered_ols(sd,X,g1); out[nm]={'b':b[1:].tolist(),'t':t[1:].tolist(),'p':p[1:].tolist(),'ci':ci[1:].tolist()}
out['r_within']=float(np.corrcoef(cd,sd)[0,1])
# sessions: sub-query length vs turn
out['r_ql_turn']=float(np.corrcoef(ql,turn)[0,1]); out['r_ql_sim']=float(np.corrcoef(ql,sim)[0,1]); out['r_ql_ctx']=float(np.corrcoef(ql,ctx)[0,1])
# keyword drift: single vectorizer fit on all sub-queries
vec=TfidfVectorizer().fit([x['subQuery'] for x in D if x.get('subQuery')])
sess=collections.defaultdict(list)
for x in D: sess[x['sessionId']].append(x)
pairs=collections.defaultdict(list); rec=[]
for s,v in sess.items():
    v=sorted(v,key=lambda z:z['turnNumber']); q=[z['subQuery'] for z in v]
    if len(q)<2: continue
    M=vec.transform(q)
    for i in range(len(q)-1):
        c=float(cosine_similarity(M[i],M[i+1])[0,0]); pairs[i+1].append(c); rec.append((s,i+1,c))
out['drift']={k:[float(np.mean(v)),len(v),float(np.std(v,ddof=1)/math.sqrt(len(v)))] for k,v in sorted(pairs.items())}
gs=[r_[0] for r_ in rec]; pi=np.array([r_[1] for r_ in rec],float); cv=np.array([r_[2] for r_ in rec])
b,se,t,p,ci,G=clustered_ols(cv,pi,gs); out['drift_slope']=dict(b=float(b[1]),p=float(p[1]),ci=ci[1].tolist(),n=len(cv))
# AUROC with bootstrap
from sklearn.metrics import roc_auc_score
L=[x for x in D if x.get('wasCorrect') is not None]; y=np.array([1 if x['wasCorrect'] else 0 for x in L])
tt=np.array([x['turnNumber'] for x in L],float); cc=np.array([x['contextTokenCount'] for x in L],float); gg=np.array([x['similarityScore'] for x in L])
cb=np.mean([x['contextTokenCount'] for x in D if x['turnNumber']==1])
conf=gg*np.exp(-0.18*tt)*(1-0.09*np.log(np.maximum(cc/cb,1e-9)))
sc={'Turn-aware':conf,'Turn only':-tt,'Context only':-cc,'Similarity only':gg}
rng=np.random.default_rng(1); au={}
for k,v in sc.items():
    a=roc_auc_score(y,v); bs=[]
    for _ in range(2000):
        i=rng.integers(0,len(y),len(y))
        if len(set(y[i]))<2: continue
        bs.append(roc_auc_score(y[i],v[i]))
    au[k]=[float(a)]+np.percentile(bs,[2.5,97.5]).tolist()
out['auroc']=au; out['n_labeled']=len(L); out['wrong']=int((1-y).sum()); out['labeled_by_turn']=dict(collections.Counter(int(x['turnNumber']) for x in L))
dd=[]
for _ in range(2000):
    i=rng.integers(0,len(y),len(y))
    if len(set(y[i]))<2: continue
    dd.append(roc_auc_score(y[i],-cc[i])-roc_auc_score(y[i],-tt[i]))
out['auc_diff_ctx_turn_ci']=np.percentile(dd,[2.5,97.5]).tolist()
out['anchoring']=dict(collections.Counter(bool(x['anchoringEnabled']) for x in D))
out['ptype_sessions']={k:v for k,v in collections.Counter(sess_[0]['problemType'] for sess_ in sess.values()).items()}
json.dump(out,open('results.json','w'),indent=1,default=float)
print(json.dumps(out,indent=1,default=float))
