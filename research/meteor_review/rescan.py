import json, glob, os, numpy as np, cv2, rawpy
A="/data/raw/A7C2/10051213/"; S="/data/meteor_work/claude_sony/"
ex=json.load(open(S+"composite_16mm/exif.json"))
names=[n for n in sorted(ex) if "WZP09358"<=n<="WZP09982" and ex[n][2]==15.0]
known=set(open(S+"sony_meteors.txt").read().split())
def th(n):
    with rawpy.imread(A+n+".ARW") as r: t=r.extract_thumb()
    im=cv2.imdecode(np.frombuffer(t.data,np.uint8),cv2.IMREAD_GRAYSCALE)
    return cv2.resize(im,(1600,1067),interpolation=cv2.INTER_AREA).astype(np.float32)
T={}
out=[]
for i,n in enumerate(names):
    for m in names[max(0,i-2):i+3]:
        if m not in T: T[m]=th(m)
    for m in list(T):
        if m not in names[max(0,i-3):i+4]: del T[m]
    nb=[T[m] for m in names[max(0,i-2):i+3] if m!=n]
    d=T[n]-np.median(nb,0)
    d=cv2.GaussianBlur(d,(0,0),1.0); d[:15]=0
    sig=1.4826*np.median(np.abs(d-np.median(d)))
    b=((d>4*sig)*255).astype(np.uint8)
    b=cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
    L=cv2.HoughLinesP(b,1,np.pi/180,threshold=25,minLineLength=35,maxLineGap=4)
    if L is not None:
        segs=L[:,0]; ln=np.hypot(segs[:,2]-segs[:,0],segs[:,3]-segs[:,1])
        k=int(ln.argmax()); out.append(dict(name=n,time=ex[n][0][11:16],len=float(ln[k]),seg=segs[k].tolist(),known=n in known,nseg=int(len(segs))))
    if i%100==0: print(i,len(out),flush=True)
json.dump(out,open("/data/meteor_work/scratch/rescanA.json","w"),indent=1)
print("candidates",len(out),"known found",sum(o["known"] for o in out),"new",sum(not o["known"] for o in out))
