import json, numpy as np
from datetime import datetime, timedelta
P="/data/meteor_work/scratch/"; F=json.load(open(P+"features.json"))
def ts(r): t=datetime.fromisoformat(r["time"]); return t-timedelta(seconds=3508) if r["cam"]=="nikon" else t
for r in F: r["cross"]=0.0
S=[r for r in F if r["cam"]=="sony"]; N=[r for r in F if r["cam"]=="nikon"]
for a in S:
    for b in N:
        ta,tb=ts(a),ts(b)
        if tb>ta+timedelta(seconds=a["exp"]+3) or ta>tb+timedelta(seconds=b["exp"]+3): continue
        if np.degrees(np.arccos(min(1,abs(np.dot(a["normal"],b["normal"])))))<2.0: a["cross"]=b["cross"]=1.0
# adjacency = the SAME track continues in a neighbouring frame (plane / satellite), not just any line there
byname={(r["cam"],r["name"]):r for r in F}
for r in F:
    i=int(r["name"][-5:] if r["cam"]=="sony" else r["name"][4:]); r["adjacent"]=False
    for dd in (-2,-1,1,2):
        nn=(f"WZP{i+dd:05d}" if r["cam"]=="sony" else f"NKO_{i+dd}")
        q=byname.get((r["cam"],nn))
        if q is not None and np.degrees(np.arccos(min(1,abs(np.dot(r["normal"],q["normal"])))))<1.0: r["adjacent"]=True
for r in F:
    e=np.array(r["ends_cel"]); r["len_deg"]=float(np.degrees(np.arccos(np.clip(e[0]@e[1],-1,1)))); r["central"]=abs(r["peakpos"]-0.5)
json.dump(F,open(P+"features.json","w"))
cols=["off","between","adjacent","len_deg","snr","cv","width","central","gaps","ends","cross","rdist"]
X=np.array([[float(r[c]) for c in cols] for r in F]); y=np.array([r["label"] for r in F])
X[:,0]=np.minimum(X[:,0],20); X[:,11]=np.minimum(X[:,11],90)
lab=y>=0; mu,sd=X[lab].mean(0),X[lab].std(0)+1e-9; Z=(X-mu)/sd
W=np.ones(len(cols)); W[cols.index("off")]=3; W[cols.index("adjacent")]=2; W[cols.index("cross")]=2   # domain weights
Z*=W
def knn(Ztr,ytr,Zq,k):
    d=np.linalg.norm(Zq[:,None]-Ztr[None],axis=2); idx=np.argsort(d,1)[:,:k]; w=1/(np.take_along_axis(d,idx,1)+1e-6)
    return (w*(ytr[idx]==1)).sum(1)/w.sum(1)
Zl,yl=Z[lab],y[lab]; print("labelled",lab.sum(),"pos",(yl==1).sum(),"neg",(yl==0).sum(),"cross pairs",int(sum(r["cross"] for r in F)//2))
def pr(yt,yp): tp=((yp==1)&(yt==1)).sum(); return tp/max((yp==1).sum(),1), tp/max((yt==1).sum(),1)
for k in (3,5,7):
    p=np.array([knn(np.delete(Zl,i,0),np.delete(yl,i),Zl[i:i+1],k)[0] for i in range(len(yl))])
    for th in (0.3,0.5):
        P_,R_=pr(yl,(p>=th).astype(int)); print(f"kNN k={k} thr={th}: precision {P_:.3f} recall {R_:.3f}")
rule=((X[:,0]<2.5)&(X[:,1]==0)&(X[:,2]==0)).astype(int)
P_,R_=pr(yl,rule[lab]); print(f"radiant rule: precision {P_:.3f} recall {R_:.3f}")
for r,ok in zip(F,rule):
    if r["label"]==1 and not ok: print("  rule misses",r["cam"],r["name"],r["time"][11:16],"off",round(r["off"],1),"adj",r["adjacent"],"between",r["between"])
for r,ok in zip(F,rule):
    if r["label"]==0 and ok: print("  rule accepts labelled-negative",r["cam"],r["name"],r["time"][11:16],"off",round(r["off"],1))
# final score on all: kNN(k=5) probability, fused with the hard radiant gate
pk=knn(Zl,yl,Z,5)
for r,a,b in zip(F,pk,rule): r["p_knn"]=float(a); r["rule"]=int(b)
json.dump(F,open(P+"features.json","w"))
un=[r for r in F if r["label"]==-1]
print("unlabelled",len(un),"kNN>=0.5",sum(r["p_knn"]>=0.5 for r in un),"rule",sum(r["rule"] for r in un),"both",sum(r["p_knn"]>=0.5 and r["rule"] for r in un))
