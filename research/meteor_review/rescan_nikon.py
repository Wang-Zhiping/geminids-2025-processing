import json, glob, os, numpy as np, cv2, rawpy, sys
from datetime import datetime
sys.path.insert(0,"/data/code/astro-sky-processing/pipeline/"); import meteor_composite as mc
M="/data/meteor_work/"; S=M+"claude_sony/"; P="/data/meteor_work/scratch/"
files={os.path.splitext(os.path.basename(p))[0]:p for p in glob.glob("/data/raw/D600/DCIM/*/*.NEF")}
ex=json.load(open(M+"claude_nikon_composite/exif.json"))
g=np.load(M+"claude_nikon_composite/geometry.npz"); RN=dict(zip([str(x) for x in g["names"]],g["R"])); known=set(str(x) for x in g["meteors"])
known|=set(open(M+"stacking_flagged_trails.csv",encoding="utf-8-sig").read().replace(","," ").split())
LN=json.load(open(M+"calibration/lens_nikon.json")); FN,CXN,CYN=2*LN["focal_px"],2*LN["cx"]+0.5,2*LN["cy"]+0.5
gs=np.load(S+"composite_16mm/geometry.npz"); RS=dict(zip([str(x) for x in gs["names"]],gs["R"])); cr=json.load(open(S+"composite_16mm/cross_R.json"))["R"]
Rt=np.load(P+"RcelA.npy"); toC=Rt.T@RS["WZP09664"].T@RS["WZP09398"]@np.array(cr["WZP09398"]).T   # Nikon chain -> celestial
T=lambda n: datetime.fromisoformat(ex[n][0]); keys=sorted(RN)
def rz(a): a=np.radians(a); return np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
def uv(ra,de): ra,de=np.radians(ra),np.radians(de); return np.array([np.cos(de)*np.cos(ra),np.cos(de)*np.sin(ra),np.sin(de)])
rad=uv(112.3,32.5)
names=[n for n in sorted(files) if n in ex]
def th(n):
    with rawpy.imread(files[n]) as r: t=r.extract_thumb()
    im=cv2.imdecode(np.frombuffer(t.data,np.uint8),cv2.IMREAD_GRAYSCALE)
    return cv2.resize(im,(1600,int(1600*im.shape[0]/im.shape[1])),interpolation=cv2.INTER_AREA).astype(np.float32)
Tc={}; out=[]; k=(2*CXN)/1600
for i,n in enumerate(names):
    nb=[m for m in names[max(0,i-3):i+4] if m!=n and ex[m][2]==ex[n][2] and abs((T(m)-T(n)).total_seconds())<180][:4]
    if len(nb)<2: continue
    for m in [n]+nb:
        if m not in Tc: Tc[m]=th(m)
    for m in list(Tc):
        if m not in names[max(0,i-4):i+5]: del Tc[m]
    d=cv2.GaussianBlur(Tc[n]-np.median([Tc[m] for m in nb],0),(0,0),1.0); d[:15]=0
    sig=1.4826*np.median(np.abs(d-np.median(d)))
    b=cv2.morphologyEx(((d>4*sig)*255).astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
    Ls=cv2.HoughLinesP(b,1,np.pi/180,threshold=25,minLineLength=35,maxLineGap=4)
    if Ls is not None:
        s=Ls[:,0]; ln=np.hypot(s[:,2]-s[:,0],s[:,3]-s[:,1]); j=int(ln.argmax()); x1,y1,x2,y2=s[j]
        kk=min(keys,key=lambda q: abs((T(q)-T(n)).total_seconds())); dt=(T(n)-T(kk)).total_seconds()/3600*15.041
        v=mc.to_vec(np.array([[x1,y1],[x2,y2]],float)*k,FN,CXN,CYN); c=(rz(dt)@(toC@RN[kk]@v.T)).T
        nr=np.cross(c[0],c[1]); nr/=np.linalg.norm(nr); off=float(np.degrees(np.arcsin(abs(nr@rad))))
        d1,d2=[np.degrees(np.arccos(np.clip(x@rad,-1,1))) for x in c]; Lg=np.degrees(np.arccos(np.clip(c[0]@c[1],-1,1)))
        out.append(dict(name=n,time=ex[n][0][11:16],len=float(ln[j]),seg=s[j].tolist(),known=n in known,off=round(off,2),between=bool(abs(d1+d2-Lg)<0.5),near_key=abs((T(kk)-T(n)).total_seconds())))
    if i%300==0: print(i,len(names),len(out),flush=True)
byn={o["name"] for o in out}
for o in out:
    i=int(o["name"][4:]); o["adjacent"]=any(f"NKO_{i+d}" in byn for d in (-1,1))
json.dump(out,open(P+"rescan_nikon.json","w"),indent=1)
new=[o for o in out if not o["known"] and o["off"]<3 and not o["between"] and not o["adjacent"]]
print("candidates",len(out),"known",sum(o["known"] for o in out),"new geminid-like",len(new))
print([(o["name"],o["time"],o["off"]) for o in new])
