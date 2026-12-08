import numpy as np, cv2, tifffile, sys
O="/data/meteor_work/output/nikon_view1_0300-0339/"
base=np.load("/data/meteor_work/scratch/sky.npy")
L=base.mean(2); hp=L-cv2.GaussianBlur(L,(0,0),8)
mx=cv2.dilate(hp,np.ones((11,11),np.uint8))
ys,xs=np.nonzero((hp==mx)&(hp>np.percentile(hp,99.7)))
ok=(ys>20)&(xs>20)&(ys<base.shape[0]-20)&(xs<base.shape[1]-20); ys,xs=ys[ok],xs[ok]
yy,xx=np.mgrid[-20:21,-20:21]; r=np.hypot(yy,xx)
for tag,f in [("now",None),("ratio","sky_flat_d4_BEST_starCA-ratio_linear_f32.tif"),("equal","sky_flat_d4_BEST_starCA-equal_linear_f32.tif")]:
    a=base if f is None else np.nan_to_num(tifffile.imread(O+f))
    S=np.stack([a[y-20:y+21,x-20:x+21] for y,x in zip(ys,xs)])
    S=S-np.median(S[:,(r>=16)&(r<20)],1)[:,None,None,:]
    pk=S[:,20,20,1]; o=np.argsort(base[ys,xs,1]); mid=o[len(o)//3:2*len(o)//3]; br=o[-len(o)//10:]
    for g,idx in [("mid",mid),("bright",br)]:
        M=np.median(S[idx],0); s=[]
        for r0,r1 in [(0,1.5),(1.5,3),(3,5),(0,10)]:
            v=M[(r>=r0)&(r<r1)].sum(0); s.append(f"r{r0}-{r1} B/G {v[2]/v[1]:.2f} R/G {v[0]/v[1]:.2f}")
        fw=[np.sqrt((M[...,c]*r**2)[r<6].sum()/M[...,c][r<6].sum()/2) for c in range(3)]
        print(tag,g," | ".join(s)," sigma RGB",np.round(fw,2))
