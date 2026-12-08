import numpy as np, tifffile, cv2
p="/data/meteor_work/output/nikon_view1_0300-0339/sky_flat_d4_BEST_linear_f32.tif"
a=np.nan_to_num(tifffile.imread(p)).astype(np.float32)
bg=np.median(a.reshape(-1,3),0); a=a-bg
L=a.mean(2); hp=L-cv2.GaussianBlur(L,(0,0),8)
mx=cv2.dilate(hp,np.ones((11,11),np.uint8))
ys,xs=np.nonzero((hp==mx)&(hp>np.percentile(hp,99.7)))
ok=(ys>12)&(xs>12)&(ys<a.shape[0]-12)&(xs<a.shape[1]-12); ys,xs=ys[ok],xs[ok]
yy,xx=np.mgrid[-10:11,-10:11]; r=np.hypot(yy,xx)
rings=[(0,1.5),(1.5,3),(3,5),(5,8)]
peak=np.array([a[y,x] for y,x in zip(ys,xs)]).max(1)
order=np.argsort(peak); groups={"faint":order[:len(order)//3],"mid":order[len(order)//3:2*len(order)//3],"bright":order[-len(order)//10:]}
print("stars",len(ys),"sat max",a.max())
for g,idx in groups.items():
    out=[]
    for r0,r1 in rings:
        m=(r>=r0)&(r<r1)
        f=np.array([a[ys[i]-10:ys[i]+11,xs[i]-10:xs[i]+11][m].sum(0) for i in idx])
        f=np.median(f,0); out.append(f/f[1])
    tot=np.median(np.array([a[ys[i]-10:ys[i]+11,xs[i]-10:xs[i]+11][r<8].sum(0) for i in idx]),0)
    print(g, "total R/G,B/G", np.round(tot/tot[1],2), " rings:", [np.round(o[[0,2]],2).tolist() for o in out])
