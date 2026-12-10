# quick quarter-res mock-ups: Nikon View2 sky + different ground stacks (for choosing only, not final quality)
import numpy as np, cv2, tifffile
M="/Volumes/My Passport/meteor_work/"; SP="/Volumes/My Passport/meteor_work/work_finals/临时目录备份_scratchpad/"
S=tifffile.imread(M+"work_finals/user_nikon_psb_merged_16bit.tif")[::4,::4].astype(np.float32)/65535; H0,W=S.shape[:2]
print("sky",S.shape)
cands=[("A 尼康自己 21:18-22:52 双峰","nikon_2118_2252"),("B 尼康自己 22:54 大山墙","nikon_2254"),("C 尼康自己 04:28-04:44 斜坡","nikon_0428_0444"),
       ("D 索尼第14段 22:01","sony_seg14_ground_2201-2207"),("E 索尼傍晚 18:58-20:27","sony_early_ground_1858-2027")]
from PIL import Image, ImageDraw, ImageFont
font=ImageFont.truetype("/System/Library/Fonts/PingFang.ttc",44)
outs=[]
for name,f in cands:
    g=tifffile.imread(M+f"landscape_layers/{f}_rgba_f32.tif")[::4,::4].astype(np.float32); g=np.nan_to_num(g)
    sc=W/g.shape[1]; g=cv2.resize(g,(W,int(g.shape[0]*sc)),interpolation=cv2.INTER_AREA); a=g[...,3]; rgb=g[...,:3]
    m=a>0.9; L=rgb.mean(2); 
    wb=np.median(rgb[m],0); rgb=rgb*(wb.mean()/wb)
    med=np.median(L[m]); hi=np.percentile(L[m],99.7)
    p=np.log(0.42/0.088)/np.log(hi/med); T=0.088*np.clip(L/med,1e-4,None)**p; T=np.where(T>0.8,0.8+0.2*np.tanh((T-0.8)/0.2),T)
    out=rgb*(T/np.clip(L,1e-6,None))[...,None]
    sat=0.8; out=out.mean(2,keepdims=True)+(out-out.mean(2,keepdims=True))*sat
    out=out*np.array([0.93,0.98,1.10],np.float32)     # cool night tint, rough
    sky_rows=np.array([np.argmax(a[:,c]>0.5) if (a[:,c]>0.5).any() else a.shape[0] for c in range(W)])
    low=int(np.percentile(sky_rows,97)); dy=max(H0-40-low, H0+150-g.shape[0])
    Hc=min(dy+g.shape[0], int(H0*1.28)); C=np.zeros((Hc,W,3),np.float32); C[:H0]=S
    fill=cv2.GaussianBlur(S[H0-60:H0-5],(0,0),15).mean(0); C[H0:]=fill[None]
    # horizon glow + extinction, rough
    hor=cv2.GaussianBlur((sky_rows+dy).astype(np.float32)[None],(0,0),120)[0]; rows=np.arange(Hc)[:,None]
    dd=np.clip(hor[None]+50-rows,0,None); gl=0.3*(0.6*np.exp(-dd/350)+0.4*np.exp(-dd/1050))
    C=C*(1-0.5*np.clip(1-dd/650,0,1)[...,None]**2)+gl[...,None]*np.array([0.20,0.21,0.27],np.float32)
    aa=np.zeros((Hc,W),np.float32); gg=np.zeros((Hc,W,3),np.float32)
    y0=max(dy,0); n=min(Hc-y0,g.shape[0]-(y0-dy)); aa[y0:y0+n]=a[y0-dy:y0-dy+n]; gg[y0:y0+n]=out[y0-dy:y0-dy+n]
    aa=cv2.GaussianBlur((aa>0.5).astype(np.float32),(0,0),0.8)[...,None]
    C=C*(1-aa)+gg*aa
    im=Image.fromarray((np.clip(C,0,1)*255+.5).astype(np.uint8)); ImageDraw.Draw(im).text((20,14),name,font=font,fill=(255,230,60))
    im.save(SP+f"mock_{name[0]}.jpg",quality=90); outs.append(np.asarray(im)); print(name,C.shape,"dy",dy)
f=cv2.imread(M+"output/尼康_View2加宽_版本对比/11_合成_View2天空+流星+索尼第11段雪山.jpg")[...,::-1]
f=cv2.resize(f,(W,int(f.shape[0]*W/f.shape[1])),interpolation=cv2.INTER_AREA); im=Image.fromarray(f); ImageDraw.Draw(im).text((20,14),"F 索尼第11段（现在的成品）",font=font,fill=(255,230,60))
outs=[np.asarray(Image.open(SP+f"mock_{c}.jpg")) for c in "ABCDE"]+[np.asarray(im)]
h=max(o.shape[0] for o in outs); outs=[np.pad(o,((0,h-o.shape[0]),(0,8),(0,0)),constant_values=255) for o in outs]
sheet=np.vstack([np.hstack(outs[:3]),np.full((8,outs[0].shape[1]*3,3),255,np.uint8),np.hstack(outs[3:])])
Image.fromarray(sheet).save("/Volumes/My Passport/meteor_work/output/大山合成_草稿/尼康View2_地景候选_示意小图.jpg",quality=88)
Image.fromarray(sheet).resize((sheet.shape[1]//2,sheet.shape[0]//2),Image.LANCZOS).save(SP+"mock_sheet.jpg",quality=88)
