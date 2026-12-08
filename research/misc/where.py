import sys, json, numpy as np
from datetime import datetime
sys.path.insert(0, "."); import meteor_composite as mc
work, canv, rt, lo, hi = sys.argv[1:6]
cv=json.load(open(canv)); L=cv["lens"]; mc.set_lens(L["k1"],L["k2"])
F,CX,CY=2*L["focal_px"],2*L["cx"]+0.5,2*L["cy"]+0.5; W,H=7040,4688
g=np.load(work+"/geometry.npz"); R=dict(zip([str(x) for x in g["names"]],g["R"]))
ex=json.load(open(work+"/exif.json")); Rt=np.load(rt); Rref=R[cv["ref"]]
T=lambda n: datetime.fromisoformat(ex[n][0])
def uv(ra,de):
    ra,de=np.radians(ra),np.radians(de); return np.array([np.cos(de)*np.cos(ra),np.cos(de)*np.sin(ra),np.sin(de)])
obj={"Pleiades":(56.75,24.12),"Betelgeuse":(88.79,7.41),"Belt":(84.05,-1.20),"M42":(83.82,-5.39),"Rigel":(78.63,-8.20)}
keys=[k for k in R if lo<=k<=hi]
def pix(n, ra, de):
    k=min(keys,key=lambda k: abs((T(k)-T(n)).total_seconds()))
    dt=(T(n)-T(k)).total_seconds()/3600*15.041
    v=R[k].T@Rref@Rt@uv(ra-dt,de)
    if v[2]<=0.05: return None
    return mc.to_pix(v[None],F,CX,CY)[0]
# sign check: predict key b from key a
a,b=keys[0],keys[len(keys)//2]
v1=R[b].T@Rref@Rt@uv(84,-1); dt=(T(b)-T(a)).total_seconds()/3600*15.041
v2=R[a].T@Rref@Rt@uv(84-dt,-1)
print("sign check px err", np.round(mc.to_pix(v1[None],F,CX,CY)[0]-mc.to_pix(v2[None],F,CX,CY)[0],1))
names=[n for n in sorted(ex) if lo<=n<=hi and ex[n][2]==15.0]
pick=[];last=None
for n in names:
    if last is None or (T(n)-last).total_seconds()>=600: pick.append(n); last=T(n)
pick[-1]=names[-1]
out={}
for n in pick:
    out[n]={o:(None if (p:=pix(n,*c)) is None else [float(p[0]),float(p[1])]) for o,c in obj.items()}
    def f(p): return "画外" if p is None else (f"{100*p[0]/W:4.0f}%,{100*p[1]/H:4.0f}%"+("" if 0<=p[0]<W and 0<=p[1]<H else "(画外)"))
    print(n, ex[n][0][11:16], " ".join(f"{o}:{f(out[n][o])}" for o in obj))
json.dump(dict(pick=pick,pos=out,time={n:ex[n][0][11:16] for n in pick}),open(sys.argv[6],"w"))
