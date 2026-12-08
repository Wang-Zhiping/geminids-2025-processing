import numpy as np, cv2, time
SP="/data/meteor_work/scratch/"
a=np.load(SP+"sky.npy"); R=20
H,W,_=a.shape
def rl(x,sig,it):
    ped=0.02; y=np.clip(x,-ped*0.5,None)+ped; u=y.copy()
    for _ in range(it):
        c=cv2.GaussianBlur(u,(0,0),sig); u=u*cv2.GaussianBlur(y/np.maximum(c,1e-6),(0,0),sig)
    return u-ped
res={}
for it in (10,30):
    t=time.time(); o=a.copy()
    o[...,2]=rl(a[...,2],1.22,it); o[...,0]=rl(a[...,0],0.56,it)
    print(it,"s",round(time.time()-t,1)); res[it]=o; np.save(SP+f"rl{it}.npy",o)
yy,xx=np.mgrid[-R:R+1,-R:R+1]; r=np.hypot(yy,xx)
L=a.mean(2); hp=L-cv2.GaussianBlur(L,(0,0),8); mx=cv2.dilate(hp,np.ones((21,21),np.uint8))
ys,xs=np.nonzero((hp==mx)&(hp>np.percentile(hp,99.8))); ok=(ys>R)&(xs>R)&(ys<H-R)&(xs<W-R); ys,xs=ys[ok],xs[ok]
pk=a[ys,xs].max(1); s=(pk>0.08)&(pk<0.6); ys,xs=ys[s],xs[s]
bgp=a[H//2-200:H//2+200,W//2-200:W//2+200]
for it,o in res.items():
    S=np.stack([o[y-R:y+R+1,x-R:x+R+1] for y,x in zip(ys,xs)]).astype(np.float64)
    S-=np.median(S[:,r>=16],1)[:,None,None,:]; S/=S[:,r<8].sum(1)[:,None,None,:]
    M=np.median(S,0); print(it,"core r<2 RGB",np.round(M[r<2].sum(0),3),"ring2-5",np.round(M[(r>=2)&(r<5)].sum(0),3))
lo=np.array([0.01370854,0.01352573,0.01425814]); span=0.0890679
def st(x):
    d=np.arcsinh(np.clip((x-lo)/span,0,None)*30)/np.arcsinh(30)
    return (np.clip(d,0,1)*255).astype(np.uint8)[...,::-1].copy()
rows=[]
for y,x in [(2712,1920),(1223,5966),(3241,2247),(H//2,W//2)]:
    c=lambda z:z[y-60:y+60,x-60:x+60]
    rows.append(np.hstack([cv2.resize(st(c(z)),(360,360),interpolation=cv2.INTER_NEAREST) for z in [a]+list(res.values())]))
cv2.imwrite(SP+"rl.jpg",np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,90])
