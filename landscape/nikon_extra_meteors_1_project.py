# Sony-2302 star-aligned "true position" meteor pieces -> Nikon View2 wide; which ones are not yet in the View2 meteor layer?
import json, glob, sys, numpy as np, cv2, tifffile
CODE="/Volumes/DATA/code/astro-sky-processing/pipeline"; sys.path.insert(0,CODE)
import meteor_composite as mc
from meteor_layer import pix_map, remap3
M="/Volumes/My Passport/meteor_work/"; S=M+"claude_sony/"; D=S+"sky/meteors_A_ref2302/"; P="/Volumes/My Passport/meteor_work/work_finals/临时目录备份_scratchpad/"
X0,Y0,WV,HV=-229,0,6750,4028
LN=json.load(open(M+"sky_tmp_nikon_0242_0404/canvas.json"))["lens"]; LS=json.load(open(S+"composite_16mm/cross_R.json"))["lens"]
FN,CXN,CYN=2*LN["focal_px"],2*LN["cx"]+0.5,2*LN["cy"]+0.5; FS,CXS,CYS=2*LS["focal_px"],2*LS["cx"]+0.5,2*LS["cy"]+0.5
gN=np.load(M+"claude_nikon_composite/geometry.npz"); RN=dict(zip([str(x) for x in gN["names"]],gN["R"]))
cr={k:np.array(v) for k,v in json.load(open(S+"composite_16mm/cross_R.json"))["R"].items()}
ref="NKO_6883"; srcL=dict(F=FS,CX=CXS,CY=CYS,k1=LS["k1"],k2=LS["k2"])
mc.set_lens(LN["k1"],LN["k2"])
mx,my=pix_map(cr["WZP09398"],RN[ref],X0,Y0,WV,HV,FN,CXN,CYN,src=srcL)
np.save(P+"nkmet_mx.npy",mx.astype(np.float32)); np.save(P+"nkmet_my.npy",my.astype(np.float32))
d6=tifffile.imread(M+"output/尼康_View2加宽_版本对比/6_流星层_尼康+索尼_16bit_PS版.tif").astype(np.float32)/65535
d6m=cv2.dilate(d6.max(2),np.ones((15,15),np.uint8))
names=dict(json.load(open(D+"list_true.json"))); drop=set(json.load(open(D+"drop.json")))
new=np.zeros((HV,WV,3),np.float32); old=np.zeros((HV,WV,3),np.float32); rep=[]
for n,d in sorted(names.items()):
    if n in drop: continue
    p=D+d+"/pieces/"+n+".json"
    try: m=json.load(open(p))
    except Exception as e: print("missing",n,d); continue
    if not m.get("ok"): continue
    x0,y0,x1,y1=m["bbox"]; pc=np.load(p[:-5]+".npy").astype(np.float32)
    # Nikon-view bbox of this piece
    sx=(mx>=x0)&(mx<x1-1)&(my>=y0)&(my<y1-1)
    if not sx.any(): rep.append((n,d,"outside",0,0)); continue
    ys,xs=np.where(sx); a,b,c,e=ys.min(),ys.max()+1,xs.min(),xs.max()+1
    w=remap3(np.ascontiguousarray(pc),mx[a:b,c:e]-x0,my[a:b,c:e]-y0,cv2.INTER_LINEAR); w=np.clip(np.nan_to_num(w),0,None)
    tot=float(pc.sum()); ins=float(w.sum())*( (FS/FN)**2 )
    wm=w.max(2); core=wm>0.3*wm.max()
    ov=float((d6m[a:b,c:e][core]>0.02).mean()) if core.any() else 0
    tag="have" if ov>0.5 else "new"
    (old if tag=="have" else new)[a:b,c:e]+=w
    rep.append((n,d,tag,round(ins/max(tot,1e-9),2),round(ov,2),float(wm.max()),[int((c+e)/2),int((a+b)/2)]))
json.dump(rep,open(P+"nkmet_rep.json","w"))
np.save(P+"nkmet_new.npy",new); np.save(P+"nkmet_old.npy",old)
from collections import Counter; print(Counter(r[2] for r in rep))
print("new sony",sum(r[2]=="new" and r[0].startswith("WZP") for r in rep),"new nikon",sum(r[2]=="new" and r[0].startswith("NKO") for r in rep))
v=np.dstack([np.clip(new.max(2)*8,0,1),np.clip(d6.max(2)*2,0,1),np.clip(old.max(2)*8,0,1)])
cv2.imwrite(P+"nkmet_chk.jpg",(cv2.resize(v,(2250,1343),interpolation=cv2.INTER_AREA)[...,::-1]*255).astype(np.uint8))
