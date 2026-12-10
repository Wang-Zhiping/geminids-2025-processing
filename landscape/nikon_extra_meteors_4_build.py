import json, numpy as np, cv2, tifffile, sys
sys.path.insert(0,"/Volumes/DATA/code/astro-sky-processing/pipeline"); from meteor_layer import remap3
M="/Volumes/My Passport/meteor_work/"; P="/Volumes/My Passport/meteor_work/work_finals/临时目录备份_scratchpad/"; D=M+"claude_sony/sky/meteors_A_ref2302/"
mx=np.load(P+"nkmet_mx.npy"); my=np.load(P+"nkmet_my.npy"); HV,WV=mx.shape
J=json.load(open(P+"nkdedup.json")); keep=J["keep"]; ex=J["existing"]
def same(A,B,dmax,amax):
    va,vb=np.array(A["v"]),np.array(B["v"]); ang=np.degrees(np.arccos(min(1,abs(va@vb))))
    if ang>amax: return False
    dc=np.array(B["c"])-np.array(A["c"]); perp=abs(dc[0]*va[1]-dc[1]*va[0]); along=dc@va
    lo=max(A["t0"],along+min(B["t0"],B["t1"])); hi=min(A["t1"],along+max(B["t0"],B["t1"]))
    return perp<dmax and (hi-lo)/max(1,min(A["t1"]-A["t0"],B["t1"]-B["t0"]))>0.3
keep.sort(key=lambda L:-L["flux"]); sel=[]
for L in keep:                                   # nothing parallel within 160 px of an existing or an already chosen meteor
    if any(same(E,L,160,6) for E in ex) or any(same(K,L,160,6) for K in sel): continue
    sel.append(L)
print("new meteors kept:",len(sel),"sony",sum(L["name"].startswith("WZP") for L in sel),"nikon",sum(L["name"].startswith("NKO") for L in sel))
new=np.zeros((HV,WV,3),np.float32)
for L in sel:
    p=D+L["dir"]+"/pieces/"+L["name"]; m=json.load(open(p+".json")); x0,y0=m["bbox"][:2]; a,b,c,e=L["bbox"]
    pc=np.load(p+".npy").astype(np.float32)
    new[a:b,c:e]+=np.clip(np.nan_to_num(remap3(np.ascontiguousarray(pc),mx[a:b,c:e]-x0,my[a:b,c:e]-y0,cv2.INTER_LINEAR)),0,None)
F=np.load(P+"nkmet_fit.npz"); nd=np.empty_like(new)
for c in range(3):
    xs,ys=F[f"x{c}"],F[f"y{c}"]; sl=(ys[-1]-ys[-4])/(xs[-1]-xs[-4]); nd[...,c]=np.where(new[...,c]>xs[-1],ys[-1]+(new[...,c]-xs[-1])*sl,np.interp(new[...,c],xs,ys))
gain=np.array([1.43,1.46,1.80],np.float32); col=np.array([1.0757688,1.0675031,0.8567281],np.float32)
import os; MIX=float(os.environ.get('COLMIX','0.75')); SUF=os.environ.get('SUF','')      # COLMIX=0: each meteor keeps its own colour
nd=nd*gain; lum=nd.mean(2,keepdims=True); nd=np.clip((1-MIX)*nd+MIX*lum*col,0,1)
S=tifffile.imread(M+"work_finals/user_nikon_psb_merged_16bit.tif").astype(np.float32)/65535
n=len(sel); json.dump([L["name"] for L in sel],open(M+"work_finals/nikon_view2_extra_meteors"+SUF+"_names.json","w"))
tifffile.imwrite(M+"work_finals/nikon_view2_extra_meteors"+SUF+"_16bit.tif",(nd*65535+.5).astype(np.uint16),photometric="rgb",compression="zlib")
tifffile.imwrite(M+"work_finals/user_nikon_psb_merged_plus"+SUF+"_16bit.tif",(np.clip(1-(1-S)*(1-nd),0,1)*65535+.5).astype(np.uint16),photometric="rgb")
