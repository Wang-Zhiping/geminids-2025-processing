import json, sys, numpy as np, cv2, tifffile
from datetime import datetime
sys.path.insert(0,"/data/code/astro-sky-processing/pipeline/")
import meteor_composite as mc
from sky_stack import develop
from landscape_stack import raw_info
M="/data/meteor_work/"; S=M+"claude_sony/"; D=S+"sky/meteors_A_ref2302/"; P="/data/meteor_work/scratch/"; O=M+"output/索尼广角_尼康Hα混合/"
met_file=sys.argv[1] if len(sys.argv)>1 else D+"A2302_all_times_meteors_linear_f32.tif"; tag=sys.argv[2] if len(sys.argv)>2 else ""
n="WZP09396"; path="/data/raw/A7C2/10051213/"+n+".ARW"
cache=P+"base2301.npy"
H,W=4688,7040
try: base=np.load(cache)
except FileNotFoundError:
    info=raw_info(path); rgb,_=develop(path,info,np.load(S+"sky/hotmap_sony.npy"),np.load(S+"sky/flat_sony16.npy"))
    cv=json.load(open(D+"canvas.json")); L=cv["lens"]; mc.set_lens(L["k1"],L["k2"]); F,CX,CY=2*L["focal_px"],2*L["cx"]+0.5,2*L["cy"]+0.5
    g=np.load(S+"composite_16mm/geometry.npz"); R=dict(zip([str(x) for x in g["names"]],g["R"])); ex=json.load(open(S+"composite_16mm/exif.json"))
    Rt=np.load(P+"RcelA.npy"); dt=(datetime.fromisoformat(ex[n][0])-datetime.fromisoformat(ex["WZP09398"][0])).total_seconds()/3600*15.041
    a=np.radians(-dt); Rz=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
    A_=R["WZP09398"].T@R["WZP09664"]@Rt; Mx=A_@Rz@A_.T
    GX,GY=np.meshgrid(np.arange(0,W+8,8,dtype=float),np.arange(0,H+8,8,dtype=float))
    v=mc.to_vec(np.column_stack([GX.ravel(),GY.ravel()]),F,CX,CY); p=mc.to_pix((Mx@v.T).T,F,CX,CY)
    mx=cv2.resize(p[:,0].reshape(GX.shape).astype(np.float32),(W,H)); my=cv2.resize(p[:,1].reshape(GX.shape).astype(np.float32),(W,H))
    base=np.dstack([cv2.remap(rgb[...,c],mx,my,cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_REFLECT) for c in range(3)])
    base*=np.array(json.load(open(M+"sky_layers/sony_A_2251-0134_v2_star_color.json"))["gains_rgb"],np.float32)
    np.save(cache,base)
al=cv2.imread(M+"landscape_layers/sony_A_ground_2251-0134_alpha16.png",cv2.IMREAD_UNCHANGED).astype(np.float32)/65535
al=cv2.GaussianBlur(cv2.dilate(al,np.ones((5,5))),(0,0),1.5)          # meteors stop at the skyline
met=tifffile.imread(met_file)*(1-al)[...,None]
bg=cv2.resize(cv2.medianBlur(cv2.resize(base,(W//32,H//32),interpolation=cv2.INTER_AREA),5),(W,H),interpolation=cv2.INTER_CUBIC)
x0=np.clip(base-0.92*bg,0,None); sp=np.percentile(x0,99.8)
for gm,t in [(0,"_无流星"),(2.0,"")]:
    if gm==0 and tag: continue
    x=np.clip(x0+gm*met,0,None); y=np.clip((np.arcsinh(25*x/sp)/np.arcsinh(25)-0.03)/0.97,0,1)
    cv2.imwrite(O+f"流星_2302视角_叠在2301单张原片上{tag}{t}.jpg",(y[...,::-1]*255+0.5).astype(np.uint8),[cv2.IMWRITE_JPEG_QUALITY,93])
print("ok")
