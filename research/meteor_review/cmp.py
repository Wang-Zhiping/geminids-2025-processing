import numpy as np, cv2, tifffile
O="/data/meteor_work/output/nikon_view1_0300-0339/"
base=np.load("/data/meteor_work/scratch/sky.npy")
v=base[::7,::7].reshape(-1,3)
lo=np.percentile(v,5,axis=0); span=float(np.max(np.percentile(v,99.8,axis=0)-lo))
print("lo",lo,"span",span, "sky median",np.median(v,0), "99.8",np.percentile(v,99.8,axis=0))
def st(a):
    d=np.arcsinh(np.clip((a-lo)/span,0,None)*30)/np.arcsinh(30)
    return (np.clip(d,0,1)*255).astype(np.uint8)[...,::-1].copy()
L=base.mean(2); b=cv2.blur(L,(301,301)); 
H,W=L.shape; y0,x0=H//2-350,W//2-350
crop=lambda a:a[y0:y0+700,x0:x0+700]
pan=[]
for t,f in [("now",None),("recal only","sky_flat_d4_BEST_star-recal_linear_f32.tif"),("CA ratio + recal","sky_flat_d4_BEST_starCA-ratio-recal_linear_f32.tif")]:
    a=base if f is None else np.nan_to_num(tifffile.imread(O+f))
    im=st(crop(a)); im=cv2.resize(im,(1050,1050),interpolation=cv2.INTER_NEAREST)
    cv2.putText(im,t,(15,45),cv2.FONT_HERSHEY_SIMPLEX,1.3,(0,255,255),3); pan.append(im)
cv2.imwrite(O+"compare_star_blue_fix_150pct_crop.jpg",np.hstack(pan),[cv2.IMWRITE_JPEG_QUALITY,92])
# PS-like: linear values shown as-is (sRGB assumed)
full=base[::3,::3]
ps=(np.clip(full,0,1)**(1/1)*255).astype(np.uint8)[...,::-1]
pv=st(full)
s=lambda im:cv2.resize(im,(1400,int(im.shape[0]*1400/im.shape[1])),interpolation=cv2.INTER_AREA)
a1,a2=s(ps),s(pv)
cv2.putText(a1,"TIFF as opened in PS (linear, no stretch)",(15,45),cv2.FONT_HERSHEY_SIMPLEX,1.1,(0,255,255),2)
cv2.putText(a2,"my preview (black point + asinh x30)",(15,45),cv2.FONT_HERSHEY_SIMPLEX,1.1,(0,255,255),2)
cv2.imwrite(O+"compare_PS_linear_vs_preview_stretch.jpg",np.hstack([a1,a2]),[cv2.IMWRITE_JPEG_QUALITY,88])
