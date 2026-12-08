import json, numpy as np, cv2, sys
sys.argv=[sys.argv[0],"x"]; exec(open("/data/meteor_work/scratch/sheet.py").read().split("sel=sys.argv[1]")[0])
src=open("/data/meteor_work/scratch/sheet.py").read()
exec(src[src.index("def th("):src.index("tiles=[]")])
rows=[r for r in F if r["label"]!=-1 or (r["p_knn"]>=0.5 and r["rule"])]
out={}
for r in rows:
    n=r["name"]
    if n not in seg: continue
    try:
        c=th(n); ns=[th(m) for m in nb(n) if (m in nf or m.startswith("WZP"))]
    except Exception as e: continue
    d=c-np.median(ns,0); sig=1.4826*np.median(np.abs(d-np.median(d)))
    x0,y0,x1,y1=seg[n]; L=int(np.hypot(x1-x0,y1-y0)); t=np.linspace(0.1,0.9,max(8,L))
    xs,ys=x0+(x1-x0)*t,y0+(y1-y0)*t; nx,ny=-(y1-y0)/max(L,1),(x1-x0)/max(L,1)
    on=cv2.remap(d,xs.astype(np.float32)[None],ys.astype(np.float32)[None],cv2.INTER_LINEAR)[0]
    off=np.concatenate([cv2.remap(d,(xs+s*nx).astype(np.float32)[None],(ys+s*ny).astype(np.float32)[None],cv2.INTER_LINEAR)[0] for s in (-6,6)])
    frac=float((on>3*sig).mean())
    out[n]=dict(lsnr=float((np.median(on)-np.median(off))/sig),frac=frac,label=r["label"])
json.dump(out,open("/data/meteor_work/scratch/linesnr.json","w"))
print(len(out))
