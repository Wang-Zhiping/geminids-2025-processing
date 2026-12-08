# how much large-scale H-alpha each layer keeps: scale from small scales, then ONLY scale + constant (no survey large scales)
import json,sys,numpy as np,cv2,tifffile
from PIL import Image,ImageDraw,ImageFont
M="/data/meteor_work/"; P="/data/meteor_work/scratch/"; O=M+"reference_halpha/"
layers=[("原版 d4（尼康四阶 + 索尼d4 + Hα三阶）",M+"work_finals/sony_A_2251-0134_v2_d4_ha_layer_linear_f32.tif"),
        ("第二版 d2（尼康d2 + 索尼d2 + Hα一阶）",M+"work_finals/sony_A_2251-0134_v2_d2soft_ha_layer_linear_f32.tif")]
fk=np.load(P+"ha_finkbeiner_onA.npy")
al=cv2.imread(M+"landscape_layers/sony_A_ground_2251-0134_alpha16.png",cv2.IMREAD_UNCHANGED).astype(np.float32)/65535
skyA=cv2.resize(al,(1760,1172),interpolation=cv2.INTER_AREA)<0.02
def msmooth(img,mask,sg):
    w=cv2.GaussianBlur(mask.astype(np.float32),(0,0),sg); v=cv2.GaussianBlur(np.where(mask,img,0).astype(np.float32),(0,0),sg); return v/np.maximum(w,1e-3)
Q={};cov=None
for nm,f in layers:
    ha=np.nan_to_num(tifffile.imread(f).astype(np.float32)); ha=ha[...,0] if ha.ndim==3 else ha
    q=cv2.GaussianBlur(cv2.resize(ha,(1760,1172),interpolation=cv2.INTER_AREA),(0,0),1.2)
    c=cv2.resize(cv2.blur((ha>0).astype(np.float32),(101,101)),(1760,1172),interpolation=cv2.INTER_AREA)>0.08
    cov=c if cov is None else cov&c; Q[nm]=q
sky=skyA&cov; sky&=cv2.erode(sky.astype(np.uint8),np.ones((15,15)))>0
fnt=ImageFont.truetype("/System/Library/Fonts/PingFang.ttc",30); big=ImageFont.truetype("/System/Library/Fonts/PingFang.ttc",34)
def st(img,lo,hi): return (np.clip((np.log10(np.clip(img,lo,None))-np.log10(lo))/(np.log10(hi)-np.log10(lo)),0,1)*255).astype(np.uint8)
lo,hi=1.0,np.percentile(fk[sky],99.7); panels=[]; res={}
x0,x1=np.nonzero(sky.any(0))[0][[0,-1]]; y0,y1=np.nonzero(sky.any(1))[0][[0,-1]]
def crop(a): return a[y0:y1+1,x0:x1+1]
for nm,q in Q.items():
    qs,fs=msmooth(q,sky,40),msmooth(fk,sky,40); x,y=(q-qs)[sky],(fk-fs)[sky]; m=np.ones(len(y),bool)
    for _ in range(8):
        k1=float((x[m]*y[m]).sum()/(x[m]**2).sum()); r=y-k1*x; s_=1.4826*np.median(np.abs(r[m])); m=np.abs(r)<2.5*s_
    k2=float((y[m]**2).sum()/(x[m]*y[m]).sum()); k=np.sqrt(k1*k2)
    c0=float(np.median((fk-k*q)[sky])); pred=k*q+c0
    L=msmooth(pred,sky,40)[sky]; Lf=msmooth(fk,sky,40)[sky]
    lcorr=float(np.corrcoef(L,Lf)[0,1]); slope=float(np.polyfit(Lf,L,1)[0])
    rr=np.log2(np.clip(pred[sky],0.5,None)/np.clip(fk[sky],0.5,None)); g=float((np.abs(rr)<0.5).mean()*100)
    res[nm]=dict(k=float(k),offset=c0,large_scale_corr=lcorr,large_scale_slope=slope,green=g,red=float((rr>=0.5).mean()*100),blue=float((rr<=-0.5).mean()*100))
    print(nm,res[nm])
    a=st(pred,lo,hi); a[~sky]=0
    ratio=np.log2(np.clip(pred,0.5,None)/np.clip(fk,0.5,None)); t=np.clip(ratio,-1,1); rc=np.zeros(t.shape+(3,),np.uint8)
    rc[...,0]=(np.clip(t,0,1)*255); rc[...,2]=(np.clip(-t,0,1)*255); rc[...,1]=(np.clip(1-abs(t),0,1)*60); rc[~sky]=0
    for img,tt in [(np.dstack([a]*3),nm+"：换算成瑞利（只用比例+常数）"),(rc,f"比值 红=你的亮 蓝=巡天亮 绿=一致  一致 {g:.0f}%  大尺度保留 {slope*100:.0f}%")]:
        im=Image.fromarray(crop(img).astype(np.uint8)); d=ImageDraw.Draw(im); d.text((10,6),tt,font=fnt,fill=(255,255,0)); panels.append(np.array(im))
b=st(fk,lo,hi); b[~sky]=0; im=Image.fromarray(np.dstack([crop(b)]*3)); d=ImageDraw.Draw(im); d.text((10,6),"Finkbeiner 巡天（参照）",font=fnt,fill=(255,255,0)); panels.insert(0,np.array(im))
Wd=max(p.shape[1] for p in panels); out=np.vstack([np.pad(p,((0,6),(0,Wd-p.shape[1]),(0,0))) for p in panels])
Image.fromarray(out).save(O+"Hα对比_d4原版_vs_d2第二版.jpg",quality=90); json.dump(res,open(O+"Hα对比_d4_vs_d2_数值.json","w"),ensure_ascii=False,indent=1); print(out.shape)
