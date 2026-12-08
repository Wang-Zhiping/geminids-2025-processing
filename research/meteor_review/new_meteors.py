# extract the newly confirmed meteors onto the 23:02 canvas: true position, and (if outside / behind the ground) rotated
# about the radiant axis into the frame (same as relocate.py)
import json, glob, os, sys, numpy as np, cv2, rawpy
from concurrent.futures import ProcessPoolExecutor
W0="/data/code/astro-sky-processing/pipeline/"
sys.path.insert(0,W0); sys.path.insert(0,"/data/meteor_work/scratch")
import meteor_composite as mc
from meteor_layer import _extract_one
from landscape_stack import raw_info
import newR
P="/data/meteor_work/scratch/"; M="/data/meteor_work/"; S=M+"claude_sony/"; D=S+"sky/meteors_A_ref2302/"
A="/data/raw/A7C2/10051213/"
nf={os.path.splitext(os.path.basename(p))[0]:p for p in glob.glob("/data/raw/D600/DCIM/*/*.NEF")}
path=lambda n: A+n+".ARW" if n.startswith("WZP") else nf[n]
cv=json.load(open(D+"canvas.json")); LC=cv["lens"]; FC,CXC,CYC=2*LC["focal_px"],2*LC["cx"]+0.5,2*LC["cy"]+0.5; W,H=7040,4688
crS=json.load(open(S+"composite_16mm/cross_R.json")); LS=crS["lens"]; LN=json.load(open(M+"calibration/lens_nikon.json"))
Rref=np.array(crS["R"]["WZP09398"]); gref=dict(zip([str(x) for x in np.load(D+"dst_geometry.npz")["names"]],np.load(D+"dst_geometry.npz")["R"]))[cv["ref"]]
canvas=dict(canvas=cv["canvas"],Rref=gref)
rad=newR.toC.T@np.array([np.cos(np.radians(32.5))*np.cos(np.radians(112.3)),np.cos(np.radians(32.5))*np.sin(np.radians(112.3)),np.sin(np.radians(32.5))])  # radiant in chain
exS=newR.exS; exN=newR.exN
F=json.load(open(P+"features.json")); seg={d["name"]:d["seg"] for d in json.load(open(P+"rescanA.json"))+json.load(open(P+"rescan_nikon.json"))}
# --- the list: user-confirmed new + MetDetPy-only finds (segments from the no-opening rescan)
names=[r["name"] for r in F if r.get("label_user")==1]
extra=json.load(open(P+"extra_segs.json")) if os.path.exists(P+"extra_segs.json") else {}
seg.update(extra); names+=list(extra)
infoS=raw_info(path("WZP09400")); infoN=raw_info(path("NKO_6018"))
KW=lambda n: (infoS if n.startswith("WZP") else infoN)["W"]/1600   # thumbnail (1600 wide) -> raw pixels
def lens(n): return LS if n.startswith("WZP") else LN
def ends_chain(n):
    L=lens(n); mc.set_lens(L["k1"],L["k2"]); k=KW(n)
    v=mc.to_vec(np.array(seg[n],float).reshape(2,2)*k,L["focal_px"]*2/2*1 if False else 2*L["focal_px"],2*L["cx"]+0.5,2*L["cy"]+0.5)
    return (newR.R_for(n)@v.T).T
def tsony(n): return newR.t(exS,n) if n.startswith("WZP") else newR.t(exN,n)-3508
# radiant gate + dedupe (cross camera, and against the meteors already on the canvas)
info={}
for n in names:
    e=ends_chain(n); nr=np.cross(e[0],e[1]); nr/=np.linalg.norm(nr)
    d1,d2=[np.degrees(np.arccos(np.clip(x@rad,-1,1))) for x in e]; Lg=np.degrees(np.arccos(np.clip(e[0]@e[1],-1,1)))
    info[n]=dict(e=e,nr=nr,off=float(np.degrees(np.arcsin(abs(nr@rad)))),between=bool(abs(d1+d2-Lg)<0.5),t=tsony(n))
old=[]
for d in ["sony","nikon","other_sony16","other_sony16p7","other_sony16p8","other_nikon"]:
    for p in glob.glob(D+d+"/pieces/*.json"): old.append(json.load(open(p))["name"])
keep=[];dups=[];rej=[]
for n in sorted(names,key=lambda n:(not n.startswith("NKO"),n)):
    i=info[n]
    if i["off"]>3 or i["between"]: rej.append((n,round(i["off"],1))); continue
    dup=[m for m in keep if abs(info[m]["t"]-i["t"])<40 and np.degrees(np.arccos(min(1,abs(info[m]["nr"]@i["nr"]))))<3]
    if dup: dups.append((n,dup[0])); continue
    keep.append(n)
print("new meteors",len(names),"radiant-rejected",rej,"duplicates",dups,"kept",len(keep))
# --- jobs
def nbrs(n):
    pre,num=(n[:3],int(n[3:])) if n.startswith("WZP") else ("NKO_",int(n[4:])); ex=exS if n.startswith("WZP") else exN
    out=[]
    for d in (-1,1,-2,2,-3,3):
        m=f"{pre}{num+d:05d}" if pre=="WZP" else f"{pre}{num+d}"
        try: p=path(m)
        except KeyError: continue
        if os.path.exists(p) and m in ex and ex[m][2]==ex[n][2] and abs(newR.t(ex,m)-newR.t(ex,n))<300 and m not in names: out.append(p)
        if len(out)==4: break
    return out
def streak(n):
    L=lens(n); k=KW(n); s=np.array(seg[n],float).reshape(2,2)*k; h=(s-0.5)/2
    return [dict(p1=h[0].tolist(),p2=h[1].tolist(),length=float(np.hypot(*(h[1]-h[0]))))]
calS=dict(hot=S+"sky/hotmap_sony.npy",flat=S+"sky/flat_sony16.npy"); calN=dict(hot=M+"calibration/hotmap_nikon.npy",flat=M+"calibration/flat_nikon.npy")
al=cv2.imread(M+"landscape_layers/sony_A_ground_2251-0134_alpha16.png",cv2.IMREAD_UNCHANGED).astype(np.float32)/65535
def rot(ax,a):
    K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]); return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
mc.set_lens(LC["k1"],LC["k2"])
def proj(Q,e):
    u=(Rref.T@(Q@e.T)).T
    if (u[:,2]<0.2).any(): return None
    return mc.to_pix(u,FC,CXC,CYC)
mg=150
def ok(pp):
    if pp is None: return False
    if not ((pp[:,0]>mg)&(pp[:,0]<W-mg)&(pp[:,1]>mg)&(pp[:,1]<H-mg)).all(): return False
    return all(al[int(q[1]),int(q[0])]<=0.05 for q in np.linspace(pp[0],pp[1],12))
placed=[]
for p in glob.glob(D+"moved_*/pieces/*.json"):
    m=json.load(open(p))
    if m.get("ok"): placed.append(np.array(m["centres"][0]))
jobs_true=[];jobs_moved=[];moved=[]
for n in keep:
    cam=n.startswith("WZP"); Rm=newR.R_for(n); L=lens(n)
    cross=dict(T=np.eye(3),lens=LC)
    base=(n,path(n),nbrs(n),streak(n),Rm,canvas,L,infoS if cam else infoN,calS if cam else calN)
    jobs_true.append(base+(P+"../new_true_tmp",cross) if False else base+(D+"new_true",cross))
    mc.set_lens(LC["k1"],LC["k2"]); p0=proj(np.eye(3),info[n]["e"])
    if ok(p0): continue
    best=None
    for a in sorted(np.radians(np.arange(-180,181,1.0)),key=abs):
        Q=rot(rad,a); pp=proj(Q,info[n]["e"])
        if not ok(pp): continue
        mid=pp.mean(0)
        if any(np.hypot(*(mid-q))<300 for q in placed): continue
        best=(a,Q,mid); break
    if best is None: moved.append((n,"no place")); continue
    placed.append(best[2]); moved.append((n,round(float(np.degrees(best[0])),1)))
    jobs_moved.append((n,path(n),nbrs(n),streak(n),best[1]@Rm,canvas,L,infoS if cam else infoN,calS if cam else calN,D+"new_moved",cross))
json.dump(dict(keep=keep,rejected=rej,duplicates=dups,moved=moved,info={n:dict(off=info[n]["off"],t=info[n]["t"]) for n in keep}),open(D+"new_report.json","w"),indent=1)
print("moved",len(jobs_moved),"no place",[m for m in moved if m[1]=="no place"])
for o in (D+"new_true",D+"new_moved"): os.makedirs(o+"/pieces",exist_ok=True)
if __name__=="__main__":
    import time; t0=time.time()
    with ProcessPoolExecutor(3) as ex_:
        for i,r in enumerate(ex_.map(_extract_one,jobs_true+jobs_moved)):
            print(f"  {i+1}/{len(jobs_true)+len(jobs_moved)} {r['name']}: {'ok' if r.get('ok') else r.get('why')}  {(time.time()-t0)/60:.1f} min",flush=True)
