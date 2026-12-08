import json, glob, os, sys, numpy as np, cv2, rawpy
from datetime import datetime, timedelta
sys.path.insert(0,"/data/code/astro-sky-processing/pipeline/")
import meteor_composite as mc
M="/data/meteor_work/"; S=M+"claude_sony/"; P="/data/meteor_work/scratch/"
H1="/data/raw/"
files={os.path.splitext(os.path.basename(p))[0]:p for p in glob.glob(H1+"D600/DCIM/*/*.NEF")+glob.glob(H1+"A7C2/10051213/*.ARW")}
exN=json.load(open(M+"claude_nikon_composite/exif.json")); exS=json.load(open(S+"composite_16mm/exif.json"))
gS=np.load(S+"composite_16mm/geometry.npz"); RS=dict(zip([str(x) for x in gS["names"]],gS["R"]))
gN=np.load(M+"claude_nikon_composite/geometry.npz"); RN=dict(zip([str(x) for x in gN["names"]],gN["R"]))
cr=json.load(open(S+"composite_16mm/cross_R.json")); Rt=np.load(P+"RcelA.npy")
toC_N=Rt.T@RS["WZP09664"].T@RS["WZP09398"]@np.array(cr["R"]["WZP09398"]).T
LS=cr["lens"]; LN=json.load(open(M+"calibration/lens_nikon.json"))
def rz(a): a=np.radians(a); return np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
def uv(ra,de): ra,de=np.radians(ra),np.radians(de); return np.array([np.cos(de)*np.cos(ra),np.cos(de)*np.sin(ra),np.sin(de)])
rad=uv(112.3,32.5)
posS=set(str(x) for x in gS["meteors"])|set(open(S+"sony_meteors.txt").read().split()); posN=set(str(x) for x in gN["meteors"])
negs=set(os.path.splitext(os.path.basename(l.split(",")[0]))[0] for l in open(M+"stacking_flagged_trails.csv",encoding="utf-8-sig") if "飞机或卫星" in l or "同向" in l)
def th(n):
    with rawpy.imread(files[n]) as r: t=r.extract_thumb()
    im=cv2.imdecode(np.frombuffer(t.data,np.uint8),cv2.IMREAD_GRAYSCALE)
    return cv2.resize(im,(1600,int(1600*im.shape[0]/im.shape[1])),interpolation=cv2.INTER_AREA).astype(np.float32)
rows=[]
for cam,fn in (("sony","rescanA.json"),("nikon","rescan_nikon.json")):
    C=json.load(open(P+fn))
    ex=exS if cam=="sony" else exN; R=RS if cam=="sony" else RN; L=LS if cam=="sony" else LN
    keys=sorted(k for k in R if (("WZP09358"<=k<="WZP09982") if cam=="sony" else True))
    T=lambda n: datetime.fromisoformat(ex[n][0])
    mc.set_lens(L["k1"],L["k2"]); F,CX,CY=2*L["focal_px"],2*L["cx"]+0.5,2*L["cy"]+0.5; k=(2*CX)/1600
    for o in C:
        n=o["name"]; pre=n[:-4] if cam=="sony" else "NKO_"; i=int(n[-5:] if cam=="sony" else n[4:])
        nb=[f"WZP{i+d:05d}" if cam=="sony" else f"NKO_{i+d}" for d in (-1,1)]; nb=[m for m in nb if m in files and m in ex]
        x1,y1,x2,y2=o["seg"]
        try:
            im=th(n); ref=np.median([th(m) for m in nb],0) if nb else cv2.GaussianBlur(im,(0,0),3)
        except Exception as e: continue
        d=im-ref; Ln=max(int(np.hypot(x2-x1,y2-y1)),2)
        t=np.linspace(-0.15,1.15,int(Ln*1.3)); xs=x1+(x2-x1)*t; ys=y1+(y2-y1)*t
        nx,ny=-(y2-y1)/Ln,(x2-x1)/Ln
        prof=np.array([cv2.getRectSubPix(d,(1,1),(float(a),float(b)))[0,0] for a,b in zip(xs,ys)])
        on=prof[(t>=0)&(t<=1)]; sig=1.4826*np.median(np.abs(d-np.median(d)))+1e-6
        perp=np.array([[cv2.getRectSubPix(d,(1,1),(float(a+nx*s),float(b+ny*s)))[0,0] for s in range(-6,7)] for a,b in zip(xs[::5],ys[::5])]).mean(0)
        pk=perp.max(); width=float((perp>pk/2).sum())
        snr=float(np.median(on)/sig); cv_=float(np.std(on)/(abs(np.mean(on))+1e-6))
        peakpos=float(np.argmax(cv2.GaussianBlur(on.reshape(1,-1),(0,0),3).ravel())/len(on))
        gaps=float(np.mean(on<0.3*np.median(on)))                                  # dashed (blinking plane)
        ends=float((np.mean(on[:max(len(on)//6,1)])+np.mean(on[-max(len(on)//6,1):]))/2/(np.mean(on)+1e-6))
        kk=min(keys,key=lambda q: abs((T(q)-T(n)).total_seconds())); dt=(T(n)-T(kk)).total_seconds()/3600*15.041
        v=mc.to_vec(np.array([[x1,y1],[x2,y2]],float)*k,F,CX,CY)
        cR=(Rt.T@RS["WZP09664"].T@R[kk]) if cam=="sony" else (toC_N@R[kk])
        c=(rz(dt)@(cR@v.T)).T; nr=np.cross(c[0],c[1]); nr/=np.linalg.norm(nr)
        off=float(np.degrees(np.arcsin(abs(nr@rad)))); d1,d2=[np.degrees(np.arccos(np.clip(z@rad,-1,1))) for z in c]
        between=bool(abs(d1+d2-np.degrees(np.arccos(np.clip(c[0]@c[1],-1,1))))<0.5); rdist=float(min(d1,d2))
        lab=1 if (n in (posS if cam=="sony" else posN)) else (0 if n in negs else -1)
        rows.append(dict(cam=cam,name=n,time=ex[n][0],exp=ex[n][2],off=off,between=between,rdist=rdist,adjacent=o["adjacent"],len=o["len"],
                         snr=snr,cv=cv_,width=width,peakpos=peakpos,gaps=gaps,ends=ends,normal=nr.tolist(),ends_cel=c.tolist(),label=lab))
    print(cam,len(rows),flush=True)
# cross-camera confirmation: overlapping exposure + same great circle + overlapping arcs
for a in rows:
    a["cross"]=0.0
for a in [r for r in rows if r["cam"]=="sony"]:
    ta=datetime.fromisoformat(a["time"])
    for b in [r for r in rows if r["cam"]=="nikon"]:
        tb=datetime.fromisoformat(b["time"])
        if tb>ta+timedelta(seconds=a["exp"]+2) or ta>tb+timedelta(seconds=b["exp"]+2): continue
        ang=np.degrees(np.arccos(min(1,abs(np.dot(a["normal"],b["normal"])))))
        if ang<2.5:
            a["cross"]=b["cross"]=1.0; a["cross_with"]=b["name"]; b["cross_with"]=a["name"]
json.dump(rows,open(P+"features.json","w"),indent=1)
print("done",len(rows),"pos",sum(r["label"]==1 for r in rows),"neg",sum(r["label"]==0 for r in rows),"unlabelled",sum(r["label"]==-1 for r in rows),"cross pairs",sum(r["cross"] for r in rows)/2)
