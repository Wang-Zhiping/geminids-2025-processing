import numpy as np, tifffile, cv2
p="/data/meteor_work/output/nikon_view1_0300-0339/sky_flat_d4_BEST_linear_f32.tif"
a=np.nan_to_num(tifffile.imread(p)).astype(np.float32)
np.save("/data/meteor_work/scratch/sky.npy",a)
def measure(a,tag):
    L=a.mean(2); hp=L-cv2.GaussianBlur(L,(0,0),8)
    mx=cv2.dilate(hp,np.ones((11,11),np.uint8))
    ys,xs=np.nonzero((hp==mx)&(hp>np.percentile(hp,99.7)))
    ok=(ys>14)&(xs>14)&(ys<a.shape[0]-14)&(xs<a.shape[1]-14); ys,xs=ys[ok],xs[ok]
    yy,xx=np.mgrid[-12:13,-12:13]; r=np.hypot(yy,xx)
    ann=(r>=9)&(r<12)
    S=np.stack([a[y-12:y+13,x-12:x+13] for y,x in zip(ys,xs)])
    S=S-np.median(S[:,ann],1)[:,None,None,:]
    peak=S[:,12,12].mean(1); o=np.argsort(peak); n=len(o)
    for g,idx in [("faint",o[:n//3]),("mid",o[n//3:2*n//3]),("bright10%",o[-n//10:])]:
        res=[]
        for r0,r1 in [(0,1.5),(1.5,3),(3,6),(0,8)]:
            f=np.median(S[idx][:,(r>=r0)&(r<r1)].sum(1),0); res.append(f"{r0}-{r1}: R/G {f[0]/f[1]:.2f} B/G {f[2]/f[1]:.2f}")
        print(tag,g," | ".join(res))
measure(a,"now")
