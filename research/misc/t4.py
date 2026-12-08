import sys; sys.path.insert(0,".")
import numpy as np, cv2, time
from star_ca_fix import star_colour_fix, recalibrate, total_star_colour
SP="/data/meteor_work/scratch/"
a=np.load(SP+"sky.npy"); t=time.time()
f=star_colour_fix(a); print("fix s",time.time()-t)
f,g=recalibrate(f)
np.save(SP+"fix.npy",f)
lo=np.array([0.01370854,0.01352573,0.01425814]); span=0.0890679
def st(x):
    d=np.arcsinh(np.clip((x-lo)/span,0,None)*30)/np.arcsinh(30)
    return (np.clip(d,0,1)*255).astype(np.uint8)[...,::-1].copy()
L=cv2.GaussianBlur(a.mean(2),(0,0),3); H,W=L.shape
pts=[]; LL=L.copy(); LL[:60]=0;LL[-60:]=0;LL[:,:60]=0;LL[:,-60:]=0
for i in range(5):
    y,x=np.unravel_index(np.argmax(LL),LL.shape); pts.append((y,x)); LL[max(0,y-150):y+150,max(0,x-150):x+150]=0
rows=[]
for y,x in pts:
    c=lambda z:z[y-60:y+60,x-60:x+60]
    rows.append(np.hstack([cv2.resize(st(c(z)),(360,360),interpolation=cv2.INTER_NEAREST) for z in (a,f)]))
cv2.imwrite(SP+"t4_bright.jpg",np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,90])
y0,x0=H//2-250,W//2-250
c=lambda z:z[y0:y0+500,x0:x0+500]
cv2.imwrite(SP+"t4_field.jpg",np.hstack([cv2.resize(st(c(z)),(1000,1000),interpolation=cv2.INTER_NEAREST) for z in (a,f)]),[cv2.IMWRITE_JPEG_QUALITY,90])
print(pts)
print("after:",total_star_colour(f))
