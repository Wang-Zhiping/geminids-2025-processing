import numpy as np, cv2, tifffile
O="/data/meteor_work/output/nikon_view1_0300-0339/"
base=np.load("/data/meteor_work/scratch/sky.npy")
L=base.mean(2); hp=L-cv2.GaussianBlur(L,(0,0),8)
mx=cv2.dilate(hp,np.ones((11,11),np.uint8))
sat=cv2.dilate((base.max(2)>0.9*base.max()).astype(np.uint8),np.ones((15,15),np.uint8))>0
ys,xs=np.nonzero((hp==mx)&(hp>np.percentile(hp,99.5))&~sat)
ok=(ys>20)&(xs>20)&(ys<base.shape[0]-20)&(xs<base.shape[1]-20); ys,xs=ys[ok],xs[ok]
yy,xx=np.mgrid[-14:15,-14:15]; r=np.hypot(yy,xx)
for tag,f in [("now",None),("ratio","sky_flat_d4_BEST_starCA-ratio_linear_f32.tif")]:
    a=base if f is None else np.nan_to_num(tifffile.imread(O+f))
    S=np.stack([a[y-14:y+15,x-14:x+15] for y,x in zip(ys,xs)])
    for ap_r,(b0,b1) in [(3.5,(3.5,6.5)),(7,(10,14))]:
        bg=np.median(S[:,(r>=b0)&(r<b1)],1)
        fl=S[:,r<ap_r].sum(1)-bg*(r<ap_r).sum()
        fl=fl[(fl>0).all(1)]
        print(tag,f"aperture r<{ap_r}",len(fl),"median R/G %.3f B/G %.3f"%(np.median(fl[:,0]/fl[:,1]),np.median(fl[:,2]/fl[:,1])))
