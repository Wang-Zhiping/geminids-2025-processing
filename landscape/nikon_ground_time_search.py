# find times (19:00-09:00) where the Sony A horizon sits nicely at the bottom of the Nikon View2 wide frame
import json, sys, numpy as np, cv2
from datetime import datetime
sys.path.insert(0,"/Volumes/DATA/code/astro-sky-processing/pipeline"); import meteor_composite as mc
M="/Volumes/My Passport/meteor_work/"; S=M+"claude_sony/"; P="/Volumes/My Passport/meteor_work/work_finals/临时目录备份_scratchpad/"
X0,Y0,WV,HV=-229,0,6750,4028
LN=json.load(open(M+"sky_tmp_nikon_0242_0404/canvas.json"))["lens"]; LS=json.load(open(S+"composite_16mm/cross_R.json"))["lens"]
FN,CXN,CYN=2*LN["focal_px"],2*LN["cx"]+0.5,2*LN["cy"]+0.5; FS,CXS,CYS=2*LS["focal_px"],2*LS["cx"]+0.5,2*LS["cy"]+0.5
gN=np.load(M+"claude_nikon_composite/geometry.npz"); RN=dict(zip([str(x) for x in gN["names"]],gN["R"]))
cr={k:np.array(v) for k,v in json.load(open(S+"composite_16mm/cross_R.json"))["R"].items()}
gS=np.load(S+"composite_16mm/geometry.npz"); RS0=dict(zip([str(x) for x in gS["names"]],gS["R"]))
exS=json.load(open(S+"composite_16mm/exif.json")); t=lambda n: datetime.fromisoformat(exS[n][0]).timestamp()
toC=np.load(P+"RcelA.npy").T@RS0["WZP09664"].T@RS0["WZP09398"]@cr["WZP09398"].T
pole=toC.T@np.array([0,0,1.0]); rate=-np.radians(15.041)/3600
def rot(ax,a):
    K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]); return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
base="WZP09951"; ref="NKO_6883"
g=cv2.imread(M+"work_finals/sony_A_ground_2251-0134_for_sony_A_2251-0134_ref2302_fixed_16bit.png",cv2.IMREAD_UNCHANGED)[...,3].astype(np.float32)/65535
cols=np.arange(0,g.shape[1],40); top=np.array([np.argmax(g[:,c]>0.5) if (g[:,c]>0.5).any() else g.shape[0] for c in cols])
mc.set_lens(LS["k1"],LS["k2"]); v=mc.to_vec(np.column_stack([cols,top]).astype(float),FS,CXS,CYS)
t0=t(base); day=datetime.fromisoformat(exS[base][0]).date()
res=[]
for hh in np.arange(19,33,1/12):                    # 19:00 .. 09:00 next day, every 5 min
    T=datetime.combine(day if hh<24 else day, datetime.min.time()).timestamp()+(hh-24)*3600 if True else 0
    T=datetime(day.year,day.month,day.day).timestamp()+hh*3600-24*3600     # 'day' = the morning date of base frame
    RA=rot(pole,-rate*(T-t0))@cr[base]
    w=(RN[ref].T@RA@v.T).T; mc.set_lens(LN["k1"],LN["k2"]); q=mc.to_pix(w,FN,CXN,CYN)-[X0,Y0]; mc.set_lens(LS["k1"],LS["k2"])
    ok=(w[:,2]>0.05)&(q[:,0]>=0)&(q[:,0]<WV)
    if ok.sum()<20: continue
    span=(q[ok,0].max()-q[ok,0].min())/WV; ys=q[ok,1]
    A=np.polyfit(q[ok,0],ys,1); tilt=np.degrees(np.arctan(A[0])); ymean=float(np.median(ys))
    res.append((hh%24,round(span,2),round(tilt,1),int(ymean),int(ys.min()),int(ys.max())))
for r in res:
    print("%05.2f span %.2f tilt %5.1f  y median %d min %d max %d"%r)
print("n candidates checked",len(res))
