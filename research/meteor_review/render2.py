# two versions on the 23:01 single frame: (1) true positions only, (2) out-of-frame / behind-ground meteors rotated in
import json, glob, sys, numpy as np, tifffile, cv2, subprocess
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0,"/data/code/astro-sky-processing/pipeline/")
from meteor_layer import clean_piece
D="/data/meteor_work/claude_sony/sky/meteors_A_ref2302/"; M="/data/meteor_work/"; O=M+"output/索尼广角_尼康Hα混合/"; P="/data/meteor_work/scratch/"
drop=set(json.load(open(D+"drop.json"))); k=2.114
gS=np.array(json.load(open(M+"sky_layers/sony_A_2251-0134_v2_star_color.json"))["gains_rgb"],np.float32)
gN=np.array(json.load(open(M+"sky_layers/view2_0242-0404_extended_star_color.json"))["gains_rgb"],np.float32)
al=cv2.imread(M+"landscape_layers/sony_A_ground_2251-0134_alpha16.png",cv2.IMREAD_UNCHANGED).astype(np.float32)/65535
old_moved=set(r[0] for r in json.load(open(D+"moved_report.json")) if r[1]!="no place")
new_moved=set(n for n,a in json.load(open(D+"new_report.json"))["moved"] if a!="no place")
true_dirs=["sony","nikon","other_sony16","other_sony16p7","other_sony16p8","other_nikon","new_true"]
moved_dirs=["moved_composite_16mm","moved_composite_16p7mm","moved_composite_16p8mm","moved_nikon","new_moved"]
def pieces(dirs):
    for d in dirs:
        for p in sorted(glob.glob(D+d+"/pieces/*.json")):
            m=json.load(open(p))
            if m.get("ok") and m["name"] not in drop: yield d,m,p
def build(version):
    L=np.zeros((4688,7040,3),np.float32); names=[]
    for d,m,p in pieces(true_dirs+(moved_dirs if version=="moved" else [])):
        n=m["name"]
        if version=="moved" and d in true_dirs and (n in old_moved or n in new_moved): continue
        pc=clean_piece(np.load(p[:-5]+".npy")*(gN*k if n.startswith("NKO") else gS))
        x0,y0,x1,y1=m["bbox"]; xa,ya=max(x0,0),max(y0,0); xb,yb=min(x1,7040),min(y1,4688)
        if xa>=xb or ya>=yb: continue
        sub=pc[ya-y0:yb-y0,xa-x0:xb-x0]; vis=float((sub.sum(2)*(1-al[ya:yb,xa:xb])).sum()/(sub.sum()+1e-9))
        if vis<0.2: continue                         # (almost) all behind the mountains: not visible in this view
        L[ya:yb,xa:xb]+=sub; names.append((n,d))
    return L,names
for version,tag,title in [("true","_真实位置","真实位置（不平移）"),("moved","_平移后","画面外/山后的流星绕辐射点平移进来")]:
    L,names=build(version); n=len(set(x for x,_ in names))
    f=D+f"A2302_{version}_meteors_linear_f32.tif"; tifffile.imwrite(f,L,photometric="rgb")
    subprocess.run([sys.executable,"-I",P+"overlay_single.py",f,tag+"_新算法"],check=True)
    src=O+f"流星_2302视角_叠在2301单张原片上{tag}_新算法.jpg"; im=Image.open(src); dr=ImageDraw.Draw(im)
    fnt=ImageFont.truetype("/System/Library/Fonts/PingFang.ttc",110)
    nS=sum(1 for x,_ in set(names) if x.startswith("WZP")); nN=n-nS
    dr.text((80,60),f"23:02视角 · 双子座流星 {n} 颗 · {title}",font=fnt,fill=(255,255,255))
    dr.text((80,200),f"索尼 {nS} 颗 + 尼康 {nN} 颗 · 底图：23:01 单张原片（无堆栈）",font=ImageFont.truetype("/System/Library/Fonts/PingFang.ttc",70),fill=(220,220,220))
    out=O+f"流星_2302视角_单张底图{tag}_{n}颗.jpg"; im.save(out,quality=93); print(version,n,"sony",nS,"nikon",nN,out)
    json.dump(sorted(names),open(D+f"list_{version}.json","w"),indent=0)
