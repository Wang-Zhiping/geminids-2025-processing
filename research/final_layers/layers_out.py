import json, sys, numpy as np, tifffile, cv2, subprocess
from PIL import ImageCms
M="/data/meteor_work/"; W=M+"work_finals/"; D=M+"claude_sony/sky/meteors_A_ref2302/"; O=M+"output/索尼广角_尼康Hα混合/"
WD="/data/code/astro-sky-processing/pipeline/"
sys.path.insert(0,WD); from deliver_look import srgb_decode
icc=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
t16=lambda f,x,ph="rgb",ex=None: tifffile.imwrite(f,(np.clip(x,0,1)*65535+0.5).astype(np.uint16),photometric=ph,extrasamples=ex,extratags=[(34675,"B",len(icc),icc,True)])
X="sony_A_2251-0134_ref2302_d4_ha_x2"
lj=json.load(open(W+X+"_LOOK_f32.json")); lo=np.array(lj["black_point_rgb"],np.float32); span=float(lj["span"])
look=lambda a: np.arcsinh(np.clip((a-lo)/span,0,None)*30)/np.arcsinh(30)
# 1 sky
subprocess.run([sys.executable,WD+"deliver_look.py","--look",W+X+"_starred_LOOK_f32.tif","--out",O+"1_天空_缩星_索尼+自己Hα×2"],check=True,cwd=WD)
sky=np.clip(np.nan_to_num(tifffile.imread(W+X+"_starred_LOOK_f32.tif")[...,:3]),0,1)
lin=np.nan_to_num(tifffile.imread(W+X+"_linear_f32.tif")[...,:3].astype(np.float32)); base=look(lin)
# 2 meteors (black background, blend = Linear Dodge (Add))
for v,n in [("true",142),("moved",162)]:
    tag={"true":"真实位置","moved":"平移后"}[v]
    met=tifffile.imread(D+f"A2302_{v}_meteors_linear_f32.tif").astype(np.float32)
    d=np.clip(look(lin+met)-base,0,None); del met
    f=O+f"2_流星层_{tag}{n}颗"
    t16(f+"_16bit_PS版.tif",d)
    d32=np.clip(srgb_decode(np.clip(sky+d,0,1))-srgb_decode(sky),0,None).astype(np.float32)
    tifffile.imwrite(f+"_32bit完整版.tif",d32,photometric="rgb"); del d32
    cv2.imwrite(f+"_预览.jpg",(cv2.resize(np.clip(d,0,1),(3520,2344),interpolation=cv2.INTER_AREA)[...,::-1]*255).astype(np.uint8),[cv2.IMWRITE_JPEG_QUALITY,92])
    print(v)
print("done")
