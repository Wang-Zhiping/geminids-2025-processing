import json, glob, sys, numpy as np, tifffile, cv2
from PIL import Image, ImageDraw, ImageFont
D="/data/meteor_work/claude_sony/sky/meteors_A_ref2302/"; M="/data/meteor_work/"; O=M+"output/索尼广角_尼康Hα混合/"
drop=set(json.load(open(D+"drop.json"))); k=2.114
gS=np.array(json.load(open(M+"sky_layers/sony_A_2251-0134_v2_star_color.json"))["gains_rgb"],np.float32)
gN=np.array(json.load(open(M+"sky_layers/view2_0242-0404_extended_star_color.json"))["gains_rgb"],np.float32)
sys.path.insert(0,"/data/code/astro-sky-processing/pipeline/")
from meteor_layer import clean_piece
ex={}
for w in ["composite_16mm","composite_16p7mm","composite_16p8mm"]: ex.update(json.load(open(M+"claude_sony/"+w+"/exif.json")))
from datetime import datetime, timedelta
for kk,vv in json.load(open(M+"claude_nikon_composite/exif.json")).items():
    ex[kk]=[(datetime.fromisoformat(vv[0])-timedelta(seconds=3508)).isoformat()]+list(vv[1:])   # Nikon clock -> Sony clock
inA=lambda t: t>="22:51" or t<="01:34"
moved=set(r[0] for r in json.load(open(D+"moved_report.json")) if r[1]!="no place")
cols={"sony":(255,210,0),"nikon":(120,220,255),"other_sony16":(255,140,80),"other_sony16p7":(255,140,80),"other_sony16p8":(255,140,80),"other_nikon":(180,140,255),"moved_composite_16mm":(90,255,120),"moved_composite_16p7mm":(90,255,120),"moved_composite_16p8mm":(90,255,120),"moved_nikon":(90,255,120)}
L=np.zeros((4688,7040,3),np.float32); labels=[]; cnt={}
for d,col in cols.items():
    for p in sorted(glob.glob(D+d+"/pieces/*.json")):
        m=json.load(open(p))
        if not m.get("ok") or m["name"] in drop or (m["name"] in moved and not d.startswith("moved")): continue
        pc=clean_piece(np.load(p[:-5]+".npy")*(gN*k if "nikon" in d else gS))
        if len(sys.argv)>1 and sys.argv[1]=="nomove" and d.startswith("moved"): continue
        x0,y0,x1,y1=m["bbox"]; xa,ya=max(x0,0),max(y0,0); xb,yb=min(x1,7040),min(y1,4688)
        if xa>=xb or ya>=yb: continue
        L[ya:yb,xa:xb]+=pc[ya-y0:yb-y0,xa-x0:xb-x0]; tt=ex[m["name"]][0][11:16]; cam="尼" if m["name"].startswith("NKO") else "索"
        col=(90,255,120) if d.startswith("moved") else ((255,210,0) if inA(tt) else (255,140,80))
        labels.append((m["centres"][0],f"{cam}{tt}",col)); cnt[d]=cnt.get(d,0)+1
n=sum(cnt.values()); print(cnt,n)
tifffile.imwrite(D+"A2302_all_times_meteors_linear_f32.tif",L,photometric="rgb")
v=L.max(2); hi=np.percentile(v[v>0],99.5)
img=(np.clip(np.arcsinh(30*np.clip(L/hi,0,None))/np.arcsinh(30),0,1)*255).astype(np.uint8)
pil=Image.fromarray(cv2.resize(img,(3520,2344),interpolation=cv2.INTER_AREA)); dr=ImageDraw.Draw(pil)
f=ImageFont.truetype("/System/Library/Fonts/PingFang.ttc",34); F2=ImageFont.truetype("/System/Library/Fonts/PingFang.ttc",50)
for (x,y),t,col in labels: dr.text((x/2+20,y/2-10),t,font=f,fill=col)
dr.text((30,20),f"23:02视角 · 整晚双子座流星（真实位置 + 绕辐射点平移）（共{n}颗）",font=F2,fill=(255,255,255)); y=85
for lab,col in [("A段时间内（22:51–01:34）",(255,210,0)),("其他时间",(255,140,80)),("画面外→绕辐射点平移进来",(90,255,120)),("索=索尼  尼=尼康  时间统一为索尼时钟",(220,220,220))]:
    dr.text((30,y),"■ "+lab,font=f,fill=col); y+=45
pil.save(O+"流星_2302视角_整晚全部流星_纯流星.jpg",quality=92)
sky=tifffile.imread(M+"work_finals/sony_A_2251-0134_v2_d4_ha_x2_LOOK_f32_ref2302.tif")[...,:3]
c=np.clip(1-(1-np.clip(sky,0,1))*(1-img.astype(np.float32)/255),0,1)
cv2.imwrite(O+"流星_2302视角_整晚全部流星_叠在快速星空上.jpg",(cv2.resize(c,(3520,2344),interpolation=cv2.INTER_AREA)[...,::-1]*255).astype(np.uint8),[cv2.IMWRITE_JPEG_QUALITY,90])
