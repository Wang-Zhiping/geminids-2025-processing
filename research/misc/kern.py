import numpy as np, cv2
SP="/data/meteor_work/scratch/"
a=np.load(SP+"sky.npy")
L=a.mean(2); hp=L-cv2.GaussianBlur(L,(0,0),8); mx=cv2.dilate(hp,np.ones((21,21),np.uint8))
H,W=L.shape; R=20
ys,xs=np.nonzero((hp==mx)&(hp>np.percentile(hp,99.8)))
ok=(ys>R)&(xs>R)&(ys<H-R)&(xs<W-R); ys,xs=ys[ok],xs[ok]
pk=a[ys,xs].max(1); sel=(pk>0.08)&(pk<0.6)   # bright but unsaturated
ys,xs=ys[sel],xs[sel]; print("stars",len(ys))
yy,xx=np.mgrid[-R:R+1,-R:R+1]; r=np.hypot(yy,xx)
def stamps(y0,y1,x0,x1):
    m=(ys>=y0)&(ys<y1)&(xs>=x0)&(xs<x1)
    S=np.stack([a[y-R:y+R+1,x-R:x+R+1] for y,x in zip(ys[m],xs[m])]).astype(np.float64)
    S-=np.median(S[:,r>=16],1)[:,None,None,:]
    S/=S[:,r<8].sum(1)[:,None,None,:]
    return np.median(S,0),m.sum()
P,n=stamps(0,H,0,W)
np.save(SP+"psf.npy",P)
for c in range(3):
    p=P[...,c]; print("ch",c,"peak %.4f"%p[R,R], "frac r<2 %.3f r2-5 %.3f r5-12 %.3f"%(p[r<2].sum(),p[(r>=2)&(r<5)].sum(),p[(r>=5)&(r<12)].sum()))
# field variation: centre vs corners, B fraction in core
for nm,(y0,y1,x0,x1) in {"centre":(H//3,2*H//3,W//3,2*W//3),"TL":(0,H//3,0,W//3),"TR":(0,H//3,2*W//3,W),"BL":(2*H//3,H,0,W//3),"BR":(2*H//3,H,2*W//3,W)}.items():
    Q,k=stamps(y0,y1,x0,x1); print(nm,k,"core frac r<2 R %.3f G %.3f B %.3f"%tuple(Q[r<2].sum(0)))
