# meteor layers (Sony 23:02 view, LOOK difference layers) cropped + upscaled like nikon_sky_sony_ground.py; counts per version
import json, glob, sys, numpy as np, cv2, tifffile
from PIL import ImageCms
M="/Volumes/My Passport/meteor_work/"; D=M+"claude_sony/sky/meteors_A_ref2302/"; O=M+"output/索尼广角_尼康Hα混合/"; OUT=M+"output/尼康天景+索尼地景/"
sys.path.insert(0,"/Volumes/DATA/code/astro-sky-processing/pipeline"); from deliver_look import srgb_decode
bx0,by0,bx1,by1,s=np.load(OUT+"_tmp_full_meta.npy"); bx0,by0,bx1,by1=map(int,(bx0,by0,bx1,by1))
w,h=int((bx1-bx0)*s),int((by1-by0)*s)
icc=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
al=cv2.imread(M+"work_finals/sony_A_ground_2251-0134_for_sony_A_2251-0134_ref2302_fixed_16bit.png",cv2.IMREAD_UNCHANGED)[...,3].astype(np.float32)/65535
sky=tifffile.imread(OUT+"_tmp_full_sky.tif"); G=tifffile.imread(OUT+"_tmp_full_ground.tif"); ga=G[...,3:]
drop=set(json.load(open(D+"drop.json")))
for v,tag,n0 in [("true","真实位置",142),("moved","平移后",162)]:
    names=set(x[0] for x in json.load(open(D+f"list_{v}.json"))); inside=set()
    for p in glob.glob(D+"*/pieces/*.json"):
        m=json.load(open(p))
        if m["name"] not in names or not m.get("ok"): continue
        x0,y0,x1,y1=m["bbox"]; xa,ya,xb,yb=max(x0,bx0),max(y0,by0),min(x1,bx1),min(y1,by1)
        if xa>=xb or ya>=yb: continue
        pc=np.load(p[:-5]+".npy").sum(2); sub=pc[ya-y0:yb-y0,xa-x0:xb-x0]
        if (sub*(1-al[ya:yb,xa:xb])).sum()>0.2*pc.sum(): inside.add(m["name"])
    n=len(inside); nS=sum(x.startswith("WZP") for x in inside)
    d=tifffile.imread(O+f"2_流星层_{tag}{n0}颗_16bit_PS版.tif").astype(np.float32)/65535
    d=np.clip(cv2.resize(np.ascontiguousarray(d[by0:by1,bx0:bx1]),(w,h),interpolation=cv2.INTER_CUBIC),0,1)
    f=OUT+f"2_流星层_{tag}{n}颗"
    tifffile.imwrite(f+"_16bit_PS版.tif",(d*65535+0.5).astype(np.uint16),photometric="rgb",extratags=[(34675,"B",len(icc),icc,True)])
    tifffile.imwrite(f+"_32bit完整版.tif",np.clip(srgb_decode(np.clip(sky+d,0,1))-srgb_decode(sky),0,None).astype(np.float32),photometric="rgb")
    comp=np.clip(sky+d,0,1)*(1-ga)+G[...,:3]*ga
    np.save(OUT+f"_tmp_comp_{v}.npy",comp.astype(np.float16))
    print(v,n,"sony",nS,"nikon",n-nS)
