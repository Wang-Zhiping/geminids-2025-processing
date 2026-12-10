# ground layer delivery: linear (no stretch) + several stretch strengths to pick from; no mask (user cuts it)
import json, sys, os, numpy as np, cv2, tifffile
from PIL import Image, ImageDraw, ImageFont, ImageCms
sys.path.insert(0,"/Volumes/DATA/code/astro-sky-processing/pipeline"); from deliver_look import srgb_decode
M="/Volumes/My Passport/meteor_work/"; name=sys.argv[1]; out=sys.argv[2]; os.makedirs(os.path.dirname(out),exist_ok=True)
land=tifffile.imread(M+f"landscape_layers/{name}_rgb_f32.tif").astype(np.float32)[...,:3]
f=np.load(M+"claude_sony/sky/flat_sony16.npy").astype(np.float32); H,W=f.shape
f=cv2.resize(f.reshape(H//2,2,W//2,2).mean((1,3)),(W,H),interpolation=cv2.INTER_LINEAR)[:land.shape[0],:land.shape[1]]
rgb=np.nan_to_num(land)/f[...,None]
g=rgb[land.shape[0]//2:]                                    # lower half = ground
bp=np.percentile(g.reshape(-1,3),0.5,axis=0); Lg=(g-bp).sum(2); snow=(g-bp)[Lg>=np.percentile(Lg,98)]
wb=snow.mean()/snow.mean(0)                                  # bright snow -> neutral
lin=np.clip((rgb-bp)*wb,0,None); top=float(np.percentile(lin[land.shape[0]//2:].mean(2),99.7)); lin=lin/top   # snow ~ 1
print("black",np.round(bp,5),"snow wb",np.round(wb,3))
icc=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
def save(img,fn,linear):
    tifffile.imwrite(fn+"_32bit完整版.tif",(img if linear else srgb_decode(np.clip(img,0,None))).astype(np.float32),photometric="rgb")
    tifffile.imwrite(fn+"_16bit_PS版.tif",(np.clip(img,0,1)*65535+0.5).astype(np.uint16),photometric="rgb",extratags=[] if linear else [(34675,"B",len(icc),icc,True)])
    cv2.imwrite(fn+".jpg",(np.clip(img if not linear else img**(1/2.2),0,1)*255).astype(np.uint8)[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,93])
save(lin,out+"_0_线性未拉伸",True)
tiles=[]
for i,(k,lab) in enumerate([(3,"1_轻拉伸"),(10,"2_中拉伸"),(30,"3_强拉伸"),(100,"4_很强拉伸")]):
    s=np.arcsinh(k*lin)/np.arcsinh(k); save(s,out+f"_{lab}",False); tiles.append((s,lab))
fnt=ImageFont.truetype("/System/Library/Fonts/PingFang.ttc",40); ims=[]
for s,lab in [(lin**(1/2.2),"0_线性未拉伸（仅显示伽马）")]+tiles:
    p=Image.fromarray((cv2.resize(np.clip(s,0,1),(1200,800),interpolation=cv2.INTER_AREA)*255).astype(np.uint8)); ImageDraw.Draw(p).text((15,10),lab,font=fnt,fill=(255,255,0)); ims.append(p)
sheet=Image.new("RGB",(2*1200+10,3*810),"white")
for i,p in enumerate(ims): sheet.paste(p,((i%2)*1210,(i//2)*810))
sheet.save(out+"_拉伸对比.jpg",quality=88); print("ok")
