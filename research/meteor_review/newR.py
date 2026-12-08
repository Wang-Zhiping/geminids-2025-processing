# per-frame R (camera -> Nikon chain) for frames without a solved R: nearest solved frame + sidereal rotation about the pole
import json, numpy as np
from datetime import datetime
M="/data/meteor_work/"; S=M+"claude_sony/"
gN=np.load(M+"claude_nikon_composite/geometry.npz"); RN=dict(zip([str(x) for x in gN["names"]],gN["R"]))
exN=json.load(open(M+"claude_nikon_composite/exif.json")); exS=json.load(open(S+"composite_16mm/exif.json"))
RS={k:np.array(v) for k,v in json.load(open(S+"composite_16mm/cross_R.json"))["R"].items()}
t=lambda ex,n: datetime.fromisoformat(ex[n][0]).timestamp()
def axang(Rr):
    a=np.arccos(np.clip((np.trace(Rr)-1)/2,-1,1)); ax=np.array([Rr[2,1]-Rr[1,2],Rr[0,2]-Rr[2,0],Rr[1,0]-Rr[0,1]]); return ax/np.linalg.norm(ax),a
P="/data/meteor_work/scratch/"
cr=json.load(open(S+"composite_16mm/cross_R.json"))["R"]; gS=np.load(S+"composite_16mm/geometry.npz"); RS0=dict(zip([str(x) for x in gS["names"]],gS["R"]))
toC=np.load(P+"RcelA.npy").T@RS0["WZP09664"].T@RS0["WZP09398"]@np.array(cr["WZP09398"]).T   # Nikon chain -> celestial
pole=toC.T@np.array([0,0,1.0]); rate=-np.radians(15.041)/3600   # c = rz(+dt) toC R v  <=>  chain rotation about pole by +dt; sign fixed below
def rot(ax,a):
    K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]); return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
SIGN=-1
def R_for(n):
    if n.startswith("NKO"): base,ex=RN,exN
    else: base,ex=RS,exS
    if n in base: return base[n]
    k=min(base,key=lambda q:abs(t(ex,q)-t(ex,n))); return rot(pole,SIGN*rate*(t(ex,n)-t(ex,k)))@base[k]
if __name__=="__main__":
  for SIGN in (1,-1):
    print("SIGN",SIGN)
    def err(R1,R2): return np.degrees(axang(R1@R2.T)[1]) if not np.allclose(R1,R2) else 0
    for x,y in [("NKO_6018","NKO_6060"),("NKO_7111","NKO_7231")]:
        if x in RN and y in RN: print(x,"->",y,"pred err deg",err(rot(pole,SIGN*rate*(t(exN,y)-t(exN,x)))@RN[x],RN[y]))
    ks=sorted(RN); print("nikon pairs:",[ (ks[i],ks[i+5], round(err(rot(pole,SIGN*rate*(t(exN,ks[i+5])-t(exN,ks[i])))@RN[ks[i]],RN[ks[i+5]]),3)) for i in range(0,120,30)])
    s=sorted(k for k in RS if "WZP093"<k<"WZP0999"); print("sony pairs:",[(s[i],s[i+1],round(err(rot(pole,SIGN*rate*(t(exS,s[i+1])-t(exS,s[i])))@RS[s[i]],RS[s[i+1]]),3)) for i in range(0,len(s)-1,3)])
