import numpy as np, cv2, tifffile
base=np.load("/data/meteor_work/scratch/sky.npy")
H,W,_=base.shape; y0,x0=H//2-600,W//2-600
a=base[y0:y0+1200,x0:x0+1200].copy()
def star_chroma(a, sigma=4.0, ref=1, k=2.0):
    h,w,_=a.shape
    sm=cv2.resize(a,(w//8,h//8),interpolation=cv2.INTER_AREA)
    sm=np.dstack([cv2.medianBlur(sm[...,c],5) for c in range(3)])
    bg=cv2.resize(sm,(w,h),interpolation=cv2.INTER_CUBIC)
    S=a-bg
    L=S.mean(2)
    n=1.4826*np.median(np.abs(L-np.median(L)))
    Lb=cv2.GaussianBlur(L,(0,0),2)
    m=np.clip((Lb-k*n/2)/(2*n/2),0,1)
    m=cv2.GaussianBlur(cv2.dilate(m,np.ones((7,7),np.uint8)),(0,0),2)
    Sb=[cv2.GaussianBlur(S[...,c],(0,0),sigma) for c in range(3)]
    den=Sb[ref]
    safe=den>n*0.05
    out=a.copy()
    for c in range(3):
        if c==ref: continue
        rc=np.where(safe,Sb[c]/np.where(safe,den,1),1.0)
        rc=np.clip(rc,0,5)
        new=bg[...,c]+S[...,ref]*rc
        out[...,c]=m*new+(1-m)*a[...,c]
    return out,m
out,m=star_chroma(a)
np.save("/data/meteor_work/scratch/t2.npy",out)
lo=np.array([0.01370854,0.01352573,0.01425814]); span=0.0890679
def st(x):
    d=np.arcsinh(np.clip((x-lo)/span,0,None)*30)/np.arcsinh(30)
    return (np.clip(d,0,1)*255).astype(np.uint8)[...,::-1].copy()
c=slice(250,950)
p=[cv2.resize(st(x[c,c]),(1050,1050),interpolation=cv2.INTER_NEAREST) for x in (a,out)]
cv2.imwrite("/data/meteor_work/scratch/t2.jpg",np.hstack(p),[cv2.IMWRITE_JPEG_QUALITY,90])
# measure
L=a.mean(2); hp=L-cv2.GaussianBlur(L,(0,0),8); mx=cv2.dilate(hp,np.ones((11,11),np.uint8))
ys,xs=np.nonzero((hp==mx)&(hp>np.percentile(hp,99.5))); ok=(ys>15)&(xs>15)&(ys<1185)&(xs<1185); ys,xs=ys[ok],xs[ok]
yy,xx=np.mgrid[-14:15,-14:15]; r=np.hypot(yy,xx)
for t,x in (("now",a),("fix",out)):
    S=np.stack([x[y-14:y+15,xx_-14:xx_+15] for y,xx_ in zip(ys,xs)]); S=S-np.median(S[:,(r>=10)&(r<14)],1)[:,None,None,:]
    M=np.median(S,0); s=[]
    for r0,r1 in [(0,1.5),(1.5,3),(3,5),(0,7)]:
        v=M[(r>=r0)&(r<r1)].sum(0); s.append(f"r{r0}-{r1} R/G {v[0]/v[1]:.2f} B/G {v[2]/v[1]:.2f}")
    print(t," | ".join(s))
