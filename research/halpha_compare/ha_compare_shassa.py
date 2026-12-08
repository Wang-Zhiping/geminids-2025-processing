import json,sys,numpy as np,cv2,tifffile
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,"/data/code/astro-sky-processing/pipeline/")
import meteor_composite as mc
M="/data/meteor_work/"; P="/data/meteor_work/scratch/"; O=M+"reference_halpha/"
ha=tifffile.imread(M+"work_finals/sony_A_2251-0134_v2_d4_ha_layer_linear_f32.tif").astype(np.float32); print("layer",ha.shape)
if ha.ndim==3: ha=ha[...,0]
ha=np.nan_to_num(ha); q=cv2.resize(ha,(3520,2344),interpolation=cv2.INTER_AREA)
sh=np.load(O+"SHASSA_on_A_canvas_R.npy")
W2,H2=3520,2344
fin=np.isfinite(sh); fk=cv2.resize(np.nan_to_num(sh),(W2,H2),interpolation=cv2.INTER_AREA)/np.maximum(cv2.resize(fin.astype(np.float32),(W2,H2),interpolation=cv2.INTER_AREA),1e-3)
shcov=cv2.resize(fin.astype(np.float32),(W2,H2),interpolation=cv2.INTER_AREA)>0.99
al=cv2.imread(M+"landscape_layers/sony_A_ground_2251-0134_alpha16.png",cv2.IMREAD_UNCHANGED).astype(np.float32)/65535
sky=cv2.resize(al,(3520,2344),interpolation=cv2.INTER_AREA)<0.02
cov=cv2.resize(cv2.blur((ha>0).astype(np.float32),(101,101)),(3520,2344),interpolation=cv2.INTER_AREA)>0.08
sky&=cov&shcov
sky&=cv2.erode(sky.astype(np.uint8),np.ones((15,15)))>0
print('coverage of sky %',sky.mean()*100)
q6=cv2.GaussianBlur(q,(0,0),0.6)                                  # bring to ~6' like the survey
# linear fit (photo units -> Rayleigh) on sky pixels, robust
def msmooth(img,mask,sg):                              # smoothing that ignores masked pixels
    w=cv2.GaussianBlur(mask.astype(np.float32),(0,0),sg); v=cv2.GaussianBlur(np.where(mask,img,0).astype(np.float32),(0,0),sg); return v/np.maximum(w,1e-3)
SG=80                                                   # ~3 deg: scales the background extraction removed
qs,fs=msmooth(q6,sky,SG),msmooth(fk,sky,SG)
x,y=(q6-qs)[sky],(fk-fs)[sky]; m=np.ones(len(y),bool)
for _ in range(8):
    k=float((x[m]*y[m]).sum()/(x[m]**2).sum()); r=y-k*x; s_=1.4826*np.median(np.abs(r[m])); m=np.abs(r)<2.5*s_
k1=k; k2=float((y[m]**2).sum()/(x[m]*y[m]).sum()); k=float(np.sqrt(k1*k2)); b=0.0   # your layer is the noisy one: y-on-x biases k low, use the geometric mean of both regressions
print("k y|x",k1,"k x|y",k2)
print("scale",k,"kept %",m.mean()*100,"hp-corr",np.corrcoef(x,y)[0,1])
pred=k*(q6-qs)+fs                                       # your small/medium scales + survey large scales
lx,ly=np.log10(np.clip(pred[sky],0.3,None)),np.log10(np.clip(fk[sky],0.3,None)); corr=np.corrcoef(lx,ly)[0,1]
rr=np.log2(np.clip(pred[sky],0.5,None)/np.clip(fk[sky],0.5,None)); print("log-corr",corr,"green %",(np.abs(rr)<0.5).mean()*100,"red %",(rr>=0.5).mean()*100,"blue %",(rr<=-0.5).mean()*100)
def st(img,lo,hi): return (np.clip((np.log10(np.clip(img,lo,None))-np.log10(lo))/(np.log10(hi)-np.log10(lo)),0,1)*255).astype(np.uint8)
lo,hi=1.0,np.percentile(fk[sky],99.7)
a=st(pred,lo,hi); bimg=st(fk,lo,hi); a[~sky]=0; bimg[~(sky|(cv2.resize(al,(3520,2344))<0.02))]=0
ratio=np.log2(np.clip(pred,0.5,None)/np.clip(fk,0.5,None)); ratio[~sky]=0
rc=np.zeros(ratio.shape+(3,),np.uint8); t=np.clip(ratio/1.0,-1,1)
rc[...,0]=(np.clip(t,0,1)*255).astype(np.uint8); rc[...,2]=(np.clip(-t,0,1)*255).astype(np.uint8); rc[...,1]=(np.clip(1-abs(t),0,1)*60).astype(np.uint8); rc[~sky]=0
# labels
D=M+"claude_sony/sky/meteors_A_ref2302/"; L=json.load(open(D+"canvas.json"))["lens"]; mc.set_lens(L["k1"],L["k2"]); F,CX,CY=2*L["focal_px"],2*L["cx"]+0.5,2*L["cy"]+0.5; Rt=np.load(P+"RcelA.npy")
def uv(r,d): r,d=np.radians(r),np.radians(d); return np.array([np.cos(d)*np.cos(r),np.cos(d)*np.sin(r),np.sin(d)])
objs={"M42 猎户大星云":(83.8,-5.4),"巴纳德环":(87.5,2.0),"λ Ori 环":(83.8,9.9),"玫瑰星云":(98.0,4.9),"加州星云":(60.2,36.4),"Sh2-240":(85.3,28.0),"IC 443/水母":(94.3,22.5),"Sh2-264(λOri)":(83.8,9.9)}
fnt=ImageFont.truetype("/System/Library/Fonts/PingFang.ttc",44); big=ImageFont.truetype("/System/Library/Fonts/PingFang.ttc",64)
panels=[]
for img,title in [(np.dstack([a]*3),"你的 Hα 图层（校准后：小尺度按比例换算，大尺度借用巡天）"),(np.dstack([bimg]*3),"SHASSA 南天 Hα 巡天（0.8′，拼接 + 采样到 2′）"),(rc,"校准后比值：红=你的更亮  蓝=巡天更亮  暗绿=一致(±40%)")]:
    im=Image.fromarray(img); d=ImageDraw.Draw(im); d.text((15,10),title,font=big,fill=(255,255,0))
    for nm,(r,de) in objs.items():
        if nm.startswith("Sh2-264"): continue
        p=mc.to_pix((Rt@uv(r,de))[None],F,CX,CY)[0]/2
        if 0<p[0]<3520 and 0<p[1]<2344: d.ellipse((p[0]-10,p[1]-10,p[0]+10,p[1]+10),outline=(0,255,255),width=3); d.text((p[0]+10,p[1]-12),nm,font=fnt,fill=(0,255,255))
    panels.append(np.array(im))
out=np.vstack(panels); Image.fromarray(out).save(O+"Hα对比_校准后_你的图层_vs_SHASSA.jpg",quality=90)
# scatter
sc=np.zeros((600,600,3),np.uint8); H2,_,_=np.histogram2d(np.clip(ly,0,2.5),np.clip(lx,0,2.5),bins=600,range=[[0,2.5],[0,2.5]])
sc[...,1]=np.flipud(np.clip(np.log1p(H2)*40,0,255)).astype(np.uint8); cv2.line(sc,(0,599),(599,0),(0,0,255),1)
im=Image.fromarray(sc); d=ImageDraw.Draw(im); d.text((10,10),f"横轴 你的(log R) 纵轴 巡天(log R)\n相关系数 {corr:.2f}",font=fnt,fill=(255,255,255)); im.save(O+"Hα对比_SHASSA_散点.jpg",quality=90)
json.dump(dict(scale_R_per_unit=float(k),offset_R=float(b),log_corr=float(corr)),open(O+"Hα对比_SHASSA_数值.json","w"),indent=1)
print(out.shape)
