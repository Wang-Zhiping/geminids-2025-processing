import numpy as np, cv2
a=np.load("/data/meteor_work/scratch/sky.npy")
L=a.mean(2); hp=L-cv2.GaussianBlur(L,(0,0),8)
mx=cv2.dilate(hp,np.ones((11,11),np.uint8))
ys,xs=np.nonzero((hp==mx)&(hp>np.percentile(hp,99.7)))
ok=(ys>20)&(xs>20)&(ys<a.shape[0]-20)&(xs<a.shape[1]-20); ys,xs=ys[ok],xs[ok]
yy,xx=np.mgrid[-20:21,-20:21]; r=np.hypot(yy,xx)
S=np.stack([a[y-20:y+21,x-20:x+21] for y,x in zip(ys,xs)])
S=S-np.median(S[:,(r>=16)&(r<20)],1)[:,None,None,:]
pk=S[:,20,20,1]; o=np.argsort(pk); mid=o[len(o)//3:2*len(o)//3]
M=np.median(S[mid],0)
print("sky level per ch",np.median(a.reshape(-1,3)[::97],0))
for r0 in range(0,14):
    m=(r>=r0)&(r<r0+1); v=M[m].mean(0)
    print(r0, np.round(v/M[20,20,1]*1000,1))
