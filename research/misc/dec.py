import numpy as np, cv2, sys
SP="/data/meteor_work/scratch/"
a=np.load(SP+"sky.npy"); P=np.load(SP+"psf.npy"); R=20
N=64
def otf(p):
    z=np.zeros((N,N)); z[:41,:41]=p; z=np.roll(z,(-R,-R),(0,1)); return np.fft.fft2(z)
T=otf(P[...,1])
yy,xx=np.mgrid[-R:R+1,-R:R+1]; r=np.hypot(yy,xx)
def match_kernel(c,lam):
    Hc=otf(P[...,c]); f=np.real(np.fft.ifft2(T*np.conj(Hc)/(np.abs(Hc)**2+lam)))
    f=np.roll(f,(R,R),(0,1))[:41,:41]; return (f/f.sum()).astype(np.float32)
lo=np.array([0.01370854,0.01352573,0.01425814]); span=0.0890679
def st(x):
    d=np.arcsinh(np.clip((x-lo)/span,0,None)*30)/np.arcsinh(30)
    return (np.clip(d,0,1)*255).astype(np.uint8)[...,::-1].copy()
H,W,_=a.shape
pts=[(2712,1920),(1223,5966),(3241,2247),(H//2,W//2)]
bgpatch=(slice(H//2-300,H//2+300),slice(W//2-300,W//2+300))
res={}
for lam in [float(x) for x in sys.argv[1:]]:
    out=a.copy()
    for c in (0,2):
        k=match_kernel(c,lam); out[...,c]=cv2.filter2D(a[...,c],-1,k,borderType=cv2.BORDER_REFLECT)
        print(f"lam {lam} ch{c} kernel centre {k[R,R]:.2f} min {k.min():.3f} noise gain {np.sqrt((k**2).sum()):.2f}")
    np.save(SP+f"dec_{lam}.npy",out); res[lam]=out
# measure core fraction after on same stars
L=a.mean(2); hp=L-cv2.GaussianBlur(L,(0,0),8); mx=cv2.dilate(hp,np.ones((21,21),np.uint8))
ys,xs=np.nonzero((hp==mx)&(hp>np.percentile(hp,99.8))); ok=(ys>R)&(xs>R)&(ys<H-R)&(xs<W-R); ys,xs=ys[ok],xs[ok]
pk=a[ys,xs].max(1); s=(pk>0.08)&(pk<0.6); ys,xs=ys[s],xs[s]
for lam,o in res.items():
    S=np.stack([o[y-R:y+R+1,x-R:x+R+1] for y,x in zip(ys,xs)]).astype(np.float64)
    S-=np.median(S[:,r>=16],1)[:,None,None,:]; tot=S[:,r<8].sum(1); S/=tot[:,None,None,:]
    M=np.median(S,0); print(lam,"core r<2 RGB",np.round(M[r<2].sum(0),3),"ring2-5",np.round(M[(r>=2)&(r<5)].sum(0),3))
rows=[]
for y,x in pts:
    c=lambda z:z[y-60:y+60,x-60:x+60]
    rows.append(np.hstack([cv2.resize(st(c(z)),(360,360),interpolation=cv2.INTER_NEAREST) for z in [a]+list(res.values())]))
cv2.imwrite(SP+"dec.jpg",np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,90])
