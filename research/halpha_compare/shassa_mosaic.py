# mosaic all SHASSA continuum-corrected fields (.fl) onto the A canvas (full res), feathered; units Rayleigh
import glob,numpy as np,cv2,warnings
from astropy.io import fits
from astropy.wcs import WCS
warnings.filterwarnings("ignore")
O="/data/meteor_work/reference_halpha/"; H=O+"SHASSA/"
ra=np.load(O+"A_canvas_ra_s1.npy"); dec=np.load(O+"A_canvas_dec_s1.npy"); sh=ra.shape
cand=np.nonzero(dec.ravel()<17)[0]
r,d=np.radians(ra.ravel()[cand]),np.radians(dec.ravel()[cand]); V=np.column_stack([np.cos(d)*np.cos(r),np.cos(d)*np.sin(r),np.sin(d)]).astype(np.float32)
acc=np.zeros(cand.size,np.float32); wsum=np.zeros(cand.size,np.float32); used=[]
for f in sorted(glob.glob(H+"*.fl.fits.gz")):
    hd=fits.open(f)[0]; h=hd.header; c0r,c0d=np.radians(h["CRVAL1"]),np.radians(h["CRVAL2"])
    c0=np.array([np.cos(c0d)*np.cos(c0r),np.cos(c0d)*np.sin(c0r),np.sin(c0d)],np.float32)
    sel=np.nonzero(V@c0>np.cos(np.radians(10)))[0]
    if sel.size==0: continue
    img=hd.data.astype(np.float32)/10.0                      # dR -> R
    bad=~np.isfinite(img); img[bad]=0
    x0,x1,y0,y1=h.get("XMIN",0),h.get("XMAX",img.shape[1]-1),h.get("YMIN",0),h.get("YMAX",img.shape[0]-1)
    good=np.zeros_like(img); good[int(y0):int(y1)+1,int(x0):int(x1)+1]=1; good[bad]=0
    good=cv2.erode(good,np.ones((5,5)))                       # stay off blanked edges
    feather=cv2.distanceTransform((good>0).astype(np.uint8),cv2.DIST_L2,5); feather=np.clip(feather/80,0,1)   # ~1 deg ramp
    w=WCS(h,naxis=2); px,py=w.all_world2pix(ra.ravel()[cand][sel],dec.ravel()[cand][sel],0)
    n=px.size; C=8192; pad=(-n)%C
    mx=np.concatenate([px,np.full(pad,-10.0)]).astype(np.float32).reshape(-1,C); my=np.concatenate([py,np.full(pad,-10.0)]).astype(np.float32).reshape(-1,C)
    val=cv2.remap(img,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0).ravel()[:n]
    wt=cv2.remap(feather,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0).ravel()[:n]
    if wt.max()<=0: continue
    acc[sel]+=val*wt; wsum[sel]+=wt; used.append(h["OBJECT"].strip())
out=np.full(sh[0]*sh[1],np.nan,np.float32); ok=wsum>0.05; out[cand[ok]]=acc[ok]/wsum[ok]; out=out.reshape(sh)
np.save(O+"SHASSA_on_A_canvas_R.npy",out)
import tifffile; tifffile.imwrite(O+"SHASSA_on_A_canvas_R_f32.tif",out)
print("fields used",len(used),"covered %",np.isfinite(out).mean()*100,"pct",np.nanpercentile(out,[1,50,99,99.9]))
v=np.nan_to_num(out,nan=0); prev=(np.clip(np.log10(np.clip(v,1,None))/np.log10(max(np.nanpercentile(out,99.8),2)),0,1)*255).astype(np.uint8)
cv2.imwrite(O+"SHASSA_on_A_canvas_preview.jpg",cv2.resize(prev,(1760,1172),interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,90])
