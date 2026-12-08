import json, glob, os, numpy as np, cv2, rawpy, sys
P="/data/meteor_work/scratch/"
A="/data/raw/A7C2/10051213/"
nf={os.path.splitext(os.path.basename(p))[0]:p for p in glob.glob("/data/raw/D600/DCIM/*/*.NEF")}
path=lambda n: A+n+".ARW" if n.startswith("WZP") else nf[n]
seg={d["name"]:d["seg"] for d in json.load(open(P+"rescanA.json"))+json.load(open(P+"rescan_nikon.json"))}
F=json.load(open(P+"features.json"))
sel=sys.argv[1]
if sel=="new": rows=[r for r in F if r["label"]==-1 and r["p_knn"]>=0.5 and r["rule"]]
elif sel=="gray": rows=[r for r in F if r["label"]==-1 and ((r["p_knn"]>=0.5)!=bool(r["rule"])) and r["off"]<4]
rows.sort(key=lambda r:r["time"])
def th(n):
    with rawpy.imread(path(n)) as r: t=r.extract_thumb()
    im=cv2.imdecode(np.frombuffer(t.data,np.uint8),cv2.IMREAD_GRAYSCALE)
    return cv2.resize(im,(1600,int(1600*im.shape[0]/im.shape[1])),interpolation=cv2.INTER_AREA).astype(np.float32)
def nb(n):
    if n.startswith("WZP"): i=int(n[3:]); return [f"WZP{i+d:05d}" for d in (-2,-1,1,2)]
    i=int(n[4:]); return [f"NKO_{i+d}" for d in (-2,-1,1,2)]
tiles=[]
for r in rows:
    n=r["name"]; c=th(n); ns=[]
    for m in nb(n):
        try: ns.append(th(m))
        except Exception: pass
    x0,y0,x1,y1=seg[n]; cx,cy=(x0+x1)/2,(y0+y1)/2; h=max(60,int(max(abs(x1-x0),abs(y1-y0))*0.8))
    def cut(im):
        H,W=im.shape; a,b=int(max(0,cy-h)),int(max(0,cx-h)); return cv2.resize(im[a:a+2*h,b:b+2*h],(220,220))
    raw=cut(c); d=cut(c-np.median(ns,0))
    raw=np.clip((raw-np.percentile(raw,5))/(np.percentile(raw,99.7)-np.percentile(raw,5)+1e-3)*255,0,255)
    d=np.clip(d/(np.percentile(np.abs(d),99.9)+1e-3)*200+40,0,255)
    t=np.hstack([raw,d]).astype(np.uint8); t=cv2.cvtColor(t,cv2.COLOR_GRAY2BGR)
    cv2.putText(t,f"{n} {r['time'][11:16]} off{r['off']:.1f} p{r['p_knn']:.1f}",(3,14),0,0.42,(0,255,255),1)
    tiles.append(t)
    if len(sys.argv)>2:
        big=np.hstack([cv2.resize(raw,(360,360)),cv2.resize(d,(360,360))]).astype(np.uint8)
        cv2.imwrite(sys.argv[2]+f"/{n}.jpg",big,[cv2.IMWRITE_JPEG_QUALITY,90])
while len(tiles)%6: tiles.append(np.zeros_like(tiles[0]))
g=np.vstack([np.hstack(tiles[i:i+6]) for i in range(0,len(tiles),6)])
cv2.imwrite(P+f"sheet_{sel}.jpg",g,[cv2.IMWRITE_JPEG_QUALITY,88]); print(len(rows),g.shape)
