# line parameters of every meteor: existing View2 layer (connected components) and the candidate new pieces (warped), then duplicates
import json, numpy as np, cv2, tifffile, sys
from datetime import datetime
from scipy import ndimage as ndi
sys.path.insert(0,"/Volumes/DATA/code/astro-sky-processing/pipeline"); from meteor_layer import remap3
M="/Volumes/My Passport/meteor_work/"; P="/Volumes/My Passport/meteor_work/work_finals/临时目录备份_scratchpad/"; D=M+"claude_sony/sky/meteors_A_ref2302/"
mx=np.load(P+"nkmet_mx.npy"); my=np.load(P+"nkmet_my.npy"); HV,WV=mx.shape
def line(w, ox=0, oy=0):
    ys,xs=np.nonzero(w>0.25*w.max()); 
    if len(xs)<20: return None
    wt=w[ys,xs]; c=np.array([np.average(xs,weights=wt),np.average(ys,weights=wt)]); d=np.stack([xs,ys],1)-c
    u,s,vt=np.linalg.svd((d*wt[:,None]**.5),full_matrices=False); v=vt[0]; t=d@v
    return dict(c=(c+[ox,oy]).tolist(), v=v.tolist(), t0=float(np.percentile(t,2)), t1=float(np.percentile(t,98)), flux=float(w.sum()))
d6=tifffile.imread(M+"output/尼康_View2加宽_版本对比/6_流星层_尼康+索尼_16bit_PS版.tif").astype(np.float32).max(2)/65535
lab,n=ndi.label(cv2.dilate((d6>0.03).astype(np.uint8),np.ones((9,9)))>0); ex=[]
for i,sl in enumerate(ndi.find_objects(lab)):
    w=d6[sl]*(lab[sl]==i+1); L=line(w,sl[1].start,sl[0].start)
    if L and L["t1"]-L["t0"]>60: ex.append(L)
print("existing lines",len(ex))
names=dict(json.load(open(D+"list_true.json"))); drop=set(json.load(open(D+"drop.json"))); new=[]
for nme,d in sorted(names.items()):
    if nme in drop: continue
    p=D+d+"/pieces/"+nme+".json"; m=json.load(open(p))
    if not m.get("ok"): continue
    x0,y0,x1,y1=m["bbox"]; sx=(mx>=x0)&(mx<x1-1)&(my>=y0)&(my<y1-1)
    if not sx.any(): continue
    ys,xs=np.where(sx); a,b,c,e=ys.min(),ys.max()+1,xs.min(),xs.max()+1
    pc=np.load(p[:-5]+".npy").astype(np.float32)
    w=np.clip(np.nan_to_num(remap3(np.ascontiguousarray(pc),mx[a:b,c:e]-x0,my[a:b,c:e]-y0,cv2.INTER_LINEAR)),0,None)
    L=line(w.max(2),c,a)
    if L: L.update(name=nme,dir=d,bbox=[int(a),int(b),int(c),int(e)]); new.append(L)
exS=json.load(open(M+"claude_sony/composite_16mm/exif.json")); exN=json.load(open(M+"claude_nikon_composite/exif.json"))
def tm(n):
    e=exN.get(n) if n.startswith("NKO") else exS.get(n)
    if not e: return None
    t=datetime.fromisoformat(e[0]).timestamp(); return (t-3508 if n.startswith("NKO") else t, e[2] if len(e)>2 else 15)
def same(A,B,dmax=70,amax=4.0):
    va,vb=np.array(A["v"]),np.array(B["v"]); ang=np.degrees(np.arccos(min(1,abs(va@vb))))
    if ang>amax: return False
    dc=np.array(B["c"])-np.array(A["c"]); perp=abs(dc[0]*va[1]-dc[1]*va[0]); along=dc@va
    lo=max(A["t0"],along+min(B["t0"],B["t1"]) ); hi=min(A["t1"],along+max(B["t0"],B["t1"]))
    ov=(hi-lo)/max(1,min(A["t1"]-A["t0"],B["t1"]-B["t0"]))
    return perp<dmax and ov>0.3
out=[]
for L in new: L["dup_existing"]=any(same(E,L) for E in ex)
cand=[L for L in new if not L["dup_existing"]]; cand.sort(key=lambda L:-L["flux"]); keep=[]
for L in cand:
    t=tm(L["name"]); dup=None
    for K in keep:
        tk=tm(K["name"])
        if same(K,L) or (t and tk and abs(t[0]-tk[0])<25 and same(K,L,dmax=400,amax=10)): dup=K["name"]; break
    L["dup_new"]=dup
    if not dup: keep.append(L)
print("pieces in view",len(new),"dup of existing",sum(L["dup_existing"] for L in new),"dup among new",sum(bool(L.get("dup_new")) for L in cand),"keep",len(keep))
for L in cand:
    if L.get("dup_new"): print("  ",L["name"],"=",L["dup_new"])
json.dump(dict(keep=keep,existing=ex),open(P+"nkdedup.json","w"))
# perpendicular distance of each kept one to the nearest existing/kept parallel line (report the closest remaining pairs)
allL=ex+keep; rep=[]
for i,A in enumerate(keep):
    for B in allL:
        if B is A: continue
        if same(A,B,dmax=160,amax=6): rep.append((A["name"],B.get("name","existing"),[int(v) for v in A["c"]]))
print("remaining close parallel pairs (<160px):",rep)
