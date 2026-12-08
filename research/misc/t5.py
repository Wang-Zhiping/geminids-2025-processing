import sys; sys.path.insert(0,".")
import numpy as np, cv2
from star_ca_fix import star_colour_fix, recalibrate
SP="/data/meteor_work/scratch/"
a=np.load(SP+"sky.npy"); r10=np.load(SP+"rl10.npy")
f=star_colour_fix(r10); f,_=recalibrate(f); np.save(SP+"rl10_fix_recal.npy",f)
g,_=recalibrate(r10); np.save(SP+"rl10_recal.npy",g)
lo=np.array([0.01370854,0.01352573,0.01425814]); span=0.0890679
def st(x):
    d=np.arcsinh(np.clip((x-lo)/span,0,None)*30)/np.arcsinh(30)
    return (np.clip(d,0,1)*255).astype(np.uint8)[...,::-1].copy()
H,W,_=a.shape; rows=[]
for y,x in [(2712,1920),(1223,5966),(3241,2247),(H//2,W//2),(H//2+700,W//2-1500)]:
    c=lambda z:z[y-60:y+60,x-60:x+60]
    rows.append(np.hstack([cv2.resize(st(c(z)),(360,360),interpolation=cv2.INTER_NEAREST) for z in (a,g,f)]))
cv2.imwrite(SP+"t5.jpg",np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,90])
