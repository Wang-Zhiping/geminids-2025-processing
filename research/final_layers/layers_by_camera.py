# true-position meteor layers of the Sony 23:02 view split by camera (Sony only / Nikon only), PS-ready
import json, glob, sys, os, numpy as np, tifffile, cv2
from PIL import ImageCms
CODE=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","pipeline"); sys.path.insert(0,CODE)
from meteor_layer import clean_piece
from deliver_look import srgb_decode
M=sys.argv[1] if len(sys.argv)>1 else "/data/meteor_work/"
D=M+"claude_sony/sky/meteors_A_ref2302/"; W=M+"work_finals/"; O=M+"output/索尼广角_尼康Hα混合/"
X="sony_A_2251-0134_ref2302_d4_ha_x2"
drop=set(json.load(open(D+"drop.json"))); k=2.114
gS=np.array(json.load(open(M+"sky_layers/sony_A_2251-0134_v2_star_color.json"))["gains_rgb"],np.float32)
gN=np.array(json.load(open(M+"sky_layers/view2_0242-0404_extended_star_color.json"))["gains_rgb"],np.float32)
al=cv2.imread(M+"landscape_layers/sony_A_ground_2251-0134_alpha16.png",cv2.IMREAD_UNCHANGED).astype(np.float32)/65535
true_dirs=["sony","nikon","other_sony16","other_sony16p7","other_sony16p8","other_nikon","new_true"]
lj=json.load(open(W+X+"_LOOK_f32.json")); lo=np.array(lj["black_point_rgb"],np.float32); span=float(lj["span"])
look=lambda a: np.arcsinh(np.clip((a-lo)/span,0,None)*30)/np.arcsinh(30)
lin=np.nan_to_num(tifffile.imread(W+X+"_linear_f32.tif")[...,:3].astype(np.float32)); base=look(lin)
sky=np.clip(np.nan_to_num(tifffile.imread(W+X+"_v1.2_LOOK_f32.tif")[...,:3]),0,1)
icc=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
def pieces(pre):
    out=[]
    for d in true_dirs:
        for p in sorted(glob.glob(D+d+"/pieces/*.json")):
            m=json.load(open(p)); n=m["name"]
            if not m.get("ok") or n in drop or not n.startswith(pre): continue
            pc=clean_piece(np.load(p[:-5]+".npy")*(gN*k if pre=="NKO" else gS))
            x0,y0,x1,y1=m["bbox"]; xa,ya=max(x0,0),max(y0,0); xb,yb=min(x1,7040),min(y1,4688)
            if xa>=xb or ya>=yb: continue
            sub=pc[ya-y0:yb-y0,xa-x0:xb-x0]
            if float((sub.sum(2)*(1-al[ya:yb,xa:xb])).sum()/(sub.sum()+1e-9))<0.2: continue
            out.append((n,(ya,yb,xa,xb),sub,float(sub.max())))
    return out
def write(sel,no,tag):
    L=np.zeros((4688,7040,3),np.float32); names=set()
    for n,(ya,yb,xa,xb),sub,_ in sel: L[ya:yb,xa:xb]+=sub; names.add(n)
    d=np.clip(look(lin+L)-base,0,None); del L
    f=O+f"{no}_流星层_真实位置_{tag}{len(names)}颗"
    tifffile.imwrite(f+"_16bit_PS版.tif",(np.clip(d,0,1)*65535+0.5).astype(np.uint16),photometric="rgb",extratags=[(34675,"B",len(icc),icc,True)])
    tifffile.imwrite(f+"_32bit完整版.tif",np.clip(srgb_decode(np.clip(sky+d,0,1))-srgb_decode(sky),0,None).astype(np.float32),photometric="rgb")
    cv2.imwrite(f+"_预览.jpg",(cv2.resize(np.clip(sky+d,0,1),(3520,2344),interpolation=cv2.INTER_AREA)[...,::-1]*255).astype(np.uint8),[cv2.IMWRITE_JPEG_QUALITY,90])
    print(no,tag,len(names))
S=pieces("WZP"); N=pieces("NKO")
mode=sys.argv[2] if len(sys.argv)>2 else "split"
if mode=="split":
    write(S,"2.2","仅索尼"); write(N,"2.3","仅尼康")
elif mode.startswith("from115:"):   # start from the 2.23 set (Sony all + 60 brightest Nikon), drop the smallest
    best={}
    for n,_,_,b in N: best[n]=max(best.get(n,0),b)
    nk=set(sorted(best,key=best.get,reverse=True)[:60]); b115=S+[p for p in N if p[0] in nk]
    flux={}
    for n,_,sub,_ in b115: flux[n]=flux.get(n,0)+float(sub.sum())
    keep=set(sorted(flux,key=flux.get,reverse=True)[:int(mode.split(":")[1])])
    write([p for p in b115 if p[0] in keep],"2.5","基于115颗去掉小流星_")
elif mode.startswith("top"):   # keep only the brightest meteors of both cameras (total light of the trail)
    flux={}
    for n,_,sub,_ in S+N: flux[n]=flux.get(n,0)+float(sub.sum())
    order=sorted(flux,key=flux.get,reverse=True)
    for i,tot in enumerate(int(t) for t in mode[3:].split(",")):
        keep=set(order[:tot])
        write([p for p in S+N if p[0] in keep],f"2.{31+i}","只留最亮_")
else:   # Sony all + the brightest Nikon meteors (count = meteors, a meteor may have several pieces)
    best={}
    for n,_,_,b in N: best[n]=max(best.get(n,0),b)
    order=sorted(best,key=best.get,reverse=True); ns=len({p[0] for p in S})
    for no,tot in zip(["2.21","2.22","2.23"],[int(t) for t in mode.split(",")]):
        keep=set(order[:max(0,tot-ns)])
        write(S+[p for p in N if p[0] in keep],no,f"索尼全部+最亮尼康{len(keep)}_共")
