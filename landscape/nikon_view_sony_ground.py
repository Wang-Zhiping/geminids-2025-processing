# Sony A ground -> Nikon View2 wide (6750x4028, frame rect x0=-229), and meteor counts inside that view
import json, glob, sys, numpy as np, cv2
from datetime import datetime
CODE="/Volumes/DATA/code/astro-sky-processing/pipeline"; sys.path.insert(0,CODE)
import meteor_composite as mc
from meteor_layer import pix_map, remap3
M="/Volumes/My Passport/meteor_work/"; S=M+"claude_sony/"; D=S+"sky/meteors_A_ref2302/"; P="/Volumes/My Passport/meteor_work/work_finals/临时目录备份_scratchpad/"
OUT=M+"output/尼康天景+索尼地景/"; import os; os.makedirs(OUT,exist_ok=True)
X0,Y0,WV,HV=-229,0,6750,4028
LN=json.load(open(M+"sky_tmp_nikon_0242_0404/canvas.json"))["lens"]; LS=json.load(open(S+"composite_16mm/cross_R.json"))["lens"]
FN,CXN,CYN=2*LN["focal_px"],2*LN["cx"]+0.5,2*LN["cy"]+0.5; FS,CXS,CYS=2*LS["focal_px"],2*LS["cx"]+0.5,2*LS["cy"]+0.5
gN=np.load(M+"claude_nikon_composite/geometry.npz"); RN=dict(zip([str(x) for x in gN["names"]],gN["R"]))
cr={k:np.array(v) for k,v in json.load(open(S+"composite_16mm/cross_R.json"))["R"].items()}
gS=np.load(S+"composite_16mm/geometry.npz"); RS0=dict(zip([str(x) for x in gS["names"]],gS["R"]))
exN=json.load(open(M+"claude_nikon_composite/exif.json")); exS=json.load(open(S+"composite_16mm/exif.json"))
t=lambda ex,n: datetime.fromisoformat(ex[n][0]).timestamp()
toC=np.load(P+"RcelA.npy").T@RS0["WZP09664"].T@RS0["WZP09398"]@cr["WZP09398"].T
pole=toC.T@np.array([0,0,1.0]); rate=-np.radians(15.041)/3600; SIGN=-1
def rot(ax,a):
    K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]); return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
ref="NKO_6883"; T=t(exN,ref)-3508                      # Nikon clock -> Sony clock
base=max(k for k in cr if "WZP09358"<=k<="WZP09982")
RA=rot(pole,SIGN*rate*(T-t(exS,base)))@cr[base]        # Sony A camera at the Nikon reference time
print("base",base,"dt min",round((T-t(exS,base))/60,1))
srcL=dict(F=FS,CX=CXS,CY=CYS,k1=LS["k1"],k2=LS["k2"])
mc.set_lens(LN["k1"],LN["k2"])
mx,my=pix_map(RA,RN[ref],X0,Y0,WV,HV,FN,CXN,CYN,src=srcL)
g=cv2.imread(M+"work_finals/sony_A_ground_2251-0134_for_sony_A_2251-0134_ref2302_fixed_16bit.png",cv2.IMREAD_UNCHANGED)[...,[2,1,0,3]].astype(np.float32)/65535
rgb=remap3(np.ascontiguousarray(g[...,:3]),mx,my,cv2.INTER_LANCZOS4); al=cv2.remap(np.ascontiguousarray(g[...,3]),mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
rgb=np.clip(np.nan_to_num(rgb),0,1); al=np.clip(al,0,1)
np.save(P+"nikview_ground_alpha.npy",al.astype(np.float16))
u=np.dstack([rgb,al]); cv2.imwrite(OUT+"地景层_索尼地面_投到尼康视角_16bit_PS版.png",(u[...,[2,1,0,3]]*65535+0.5).astype(np.uint16))
print("ground covers",round(float((al>0.5).mean())*100,1),"% of the Nikon view")
# meteor centres (Sony 2302 canvas) -> Nikon view
mc.set_lens(LS["k1"],LS["k2"])
def sony_to_nik(pts):
    mc.set_lens(LS["k1"],LS["k2"]); v=mc.to_vec(np.asarray(pts,float),FS,CXS,CYS)
    w=(RN[ref].T@(cr["WZP09398"]@v.T)).T; mc.set_lens(LN["k1"],LN["k2"])
    p=mc.to_pix(w,FN,CXN,CYN); p[w[:,2]<0.05]=-1e5; return p-[X0,Y0]
drop=set(json.load(open(D+"drop.json")))
true_dirs=["sony","nikon","other_sony16","other_sony16p7","other_sony16p8","other_nikon","new_true"]
cnt={}; inside=set(); seen=set()
for d in true_dirs:
    for p in glob.glob(D+d+"/pieces/*.json"):
        m=json.load(open(p))
        if not m.get("ok") or m["name"] in drop: continue
        seen.add(m["name"]); q=sony_to_nik([m["centres"][0]])[0]; x,y=int(q[0]),int(q[1])
        if 0<=x<WV and 0<=y<HV and al[y,x]<0.5: inside.add(m["name"])
print("meteors with a true-position piece:",len(seen),"inside Nikon view (sky):",len(inside),
      "sony",sum(n.startswith("WZP") for n in inside),"nikon",sum(n.startswith("NKO") for n in inside))
