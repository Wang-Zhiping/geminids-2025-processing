import numpy as np, cv2, tifffile
D="/data/meteor_work/output/nikon_view2_0242-0404_full_check/"
a=tifffile.imread(D+"view2_full_sky_starfix_linear_f32.tif"); valid=~np.isnan(a[...,1])
G=np.nan_to_num(a[...,1]); H,W=G.shape
hp=G-cv2.GaussianBlur(G,(0,0),8)
mx=cv2.dilate(hp,np.ones((11,11),np.uint8))
ys,xs=np.nonzero((hp==mx)&(hp>np.percentile(hp[valid],99.7))&valid)
R=7; ok=(ys>R)&(xs>R)&(ys<H-R)&(xs<W-R); ys,xs=ys[ok],xs[ok]
pk=G[ys,xs]; s=pk<0.5*G.max(); ys,xs=ys[s],xs[s]
yy,xx=np.mgrid[-R:R+1,-R:R+1].astype(np.float32); circ=(xx**2+yy**2)<=R*R
E=[];F=[]
for y,x in zip(ys,xs):
    p=hp[y-R:y+R+1,x-R:x+R+1].copy(); p=np.clip(p-0.1*p.max(),0,None)*circ
    t=p.sum()
    if t<=0: E.append(np.nan);F.append(np.nan);continue
    mx_=(p*xx).sum()/t; my=(p*yy).sum()/t
    cxx=(p*(xx-mx_)**2).sum()/t; cyy=(p*(yy-my)**2).sum()/t; cxy=(p*(xx-mx_)*(yy-my)).sum()/t
    tr=cxx+cyy; d=np.sqrt(((cxx-cyy)/2)**2+cxy**2); l1=tr/2+d; l2=max(tr/2-d,1e-6)
    E.append(1-np.sqrt(l2/l1)); F.append(2.355*np.sqrt(l1))
E=np.array(E);F=np.array(F); print("stars",len(E),"median e %.3f major FWHM %.2f"%(np.nanmedian(E),np.nanmedian(F)))
# grid median
cs=200; gy,gx=H//cs+1,W//cs+1; Em=np.full((gy,gx),np.nan); Fm=np.full((gy,gx),np.nan)
iy,ix=ys//cs,xs//cs
for i in range(gy):
    for j in range(gx):
        m=(iy==i)&(ix==j)&~np.isnan(E)
        if m.sum()>=8: Em[i,j]=np.median(E[m]); Fm[i,j]=np.median(F[m])
np.save("/data/meteor_work/scratch/coma.npy",dict(Em=Em,Fm=Fm,cs=cs))
print("e percentiles",np.nanpercentile(Em,[10,50,90,99]).round(3),"FWHM",np.nanpercentile(Fm,[10,50,90,99]).round(2))
v1=Em[1157//cs:5185//cs, 929//cs:6963//cs]; print("inside View1 rect e median %.3f max %.3f"%(np.nanmedian(v1),np.nanmax(v1)))
# visual
img=cv2.imread(D+"view2_full_sky_starfix_LOOK_f32.jpg"); h2,w2=img.shape[:2]
ov=np.zeros((gy,gx,3),np.uint8)
e=np.nan_to_num(Em,nan=0)
col=cv2.applyColorMap(np.clip((e-0.05)/0.35*255,0,255).astype(np.uint8),cv2.COLORMAP_JET)
col[np.isnan(Em)]=0
col=cv2.resize(col,(w2,h2),interpolation=cv2.INTER_NEAREST)
out=cv2.addWeighted(img,0.6,col,0.4,0)
for x0,x1,y0,y1,c in [(929,6963,1157,5185,(255,255,255)),(700,7450,1157,5185,(0,255,255))]:
    sc=w2/W; cv2.rectangle(out,(int(x0*sc),int(y0*sc)),(int(x1*sc),int(y1*sc)),c,2)
for i in range(gy):
    for j in range(gx):
        if not np.isnan(Em[i,j]) and (i%2==0 and j%2==0):
            cv2.putText(out,"%.2f"%Em[i,j],(int((j*cs+20)*w2/W),int((i*cs+120)*w2/W)),0,0.32,(255,255,255),1)
cv2.imwrite(D+"check_coma_elongation_map.jpg",out,[cv2.IMWRITE_JPEG_QUALITY,90])
