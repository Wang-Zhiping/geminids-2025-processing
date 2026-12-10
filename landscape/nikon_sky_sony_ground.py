# Nikon View2 sky (5b, star-reduced) re-projected into the Sony 23:02 view (true geometry), upscaled to Nikon pixel scale;
# Sony sky fills what the Nikon did not cover; Sony ground on top. Usage: python nikon_sky_sony_ground.py SCALE OUTNAME
import json, sys, os, numpy as np, cv2, tifffile
sys.path.insert(0,"/Volumes/DATA/code/astro-sky-processing/pipeline")
import meteor_composite as mc
from meteor_layer import pix_map, remap3
s=float(sys.argv[1]); name=sys.argv[2]
M="/Volumes/My Passport/meteor_work/"; S=M+"claude_sony/"; W=M+"work_finals/"; NV=M+"output/尼康_View2加宽_版本对比/"; OUT=M+"output/尼康天景+索尼地景/"
os.makedirs(OUT,exist_ok=True)
NX0,NY0=-229,0
LN=json.load(open(M+"sky_tmp_nikon_0242_0404/canvas.json"))["lens"]; LS=json.load(open(S+"composite_16mm/cross_R.json"))["lens"]
FN,CXN,CYN=2*LN["focal_px"],2*LN["cx"]+0.5,2*LN["cy"]+0.5; FS,CXS,CYS=2*LS["focal_px"],2*LS["cx"]+0.5,2*LS["cy"]+0.5
gN=np.load(M+"claude_nikon_composite/geometry.npz"); RN=dict(zip([str(x) for x in gN["names"]],gN["R"]))
RSref=np.array(json.load(open(S+"composite_16mm/cross_R.json"))["R"]["WZP09398"])
rd16=lambda f: tifffile.imread(f).astype(np.float32)/65535
nik=rd16(NV+"5b_四阶平场+RL去蓝+中度缩星_16bit_PS版.tif")[...,:3]
son=np.clip(np.nan_to_num(tifffile.imread(W+"sony_A_2251-0134_ref2302_d4_ha_x2_starred_LOOK_f32.tif")[...,:3]),0,1)
gr=cv2.imread(W+"sony_A_ground_2251-0134_for_sony_A_2251-0134_ref2302_fixed_16bit.png",cv2.IMREAD_UNCHANGED)[...,[2,1,0,3]].astype(np.float32)/65535
# Nikon footprint in Sony px (coarse) -> crop box
def nik_to_sony_map(x0,y0,w,h,sc):
    mc.set_lens(LS["k1"],LS["k2"])
    return pix_map(RN["NKO_6883"],RSref,x0,y0,w,h,FS*sc,CXS*sc,CYS*sc,step=8,
                   src=dict(F=FN,CX=CXN,CY=CYN,k1=LN["k1"],k2=LN["k2"]))
mx,my=nik_to_sony_map(0,0,7040//4,4688//4,0.25); mx-=NX0; my-=NY0
foot=(mx>=0)&(mx<nik.shape[1])&(my>=0)&(my<nik.shape[0])
ys,xs=np.where(foot); bx0,bx1,by0=int(xs.min()*4),int(xs.max()*4),int(ys.min()*4)
bx0=max(bx0-100,0); bx1=min(bx1+100,7040); by0=max(by0-100,0); by1=4688
print("crop (Sony px)",bx0,by0,bx1,by1)
w,h=int((bx1-bx0)*s),int((by1-by0)*s)
mx,my=nik_to_sony_map(bx0*s,by0*s,w,h,s); mx-=NX0; my-=NY0
valid=((mx>=0)&(mx<nik.shape[1]-1)&(my>=0)&(my<nik.shape[0]-1)).astype(np.float32)
N=np.clip(np.nan_to_num(remap3(nik,mx,my,cv2.INTER_LANCZOS4)),0,1); del mx,my
# Sony layers, same crop, upscaled
def up(a,interp=cv2.INTER_LANCZOS4): return cv2.resize(np.ascontiguousarray(a[by0:by1,bx0:bx1]),(w,h),interpolation=interp)
Sy=np.clip(up(son),0,1); del son
G=np.clip(up(gr,cv2.INTER_LINEAR),0,1); ga=G[...,3:]
# fine alignment: tile phase correlation Nikon vs Sony (luminance, high-pass), fit an affine shift field
def hp(a): l=a.mean(2); return (l-cv2.GaussianBlur(l,(0,0),8*s)).astype(np.float32)
hn,hs=hp(N),hp(Sy); T=int(512*s); pts=[];sh=[]
inner=cv2.erode(valid,np.ones((int(60*s)|1,)*2,np.uint8))*(1-(ga[...,0]>0.01))
for y in range(0,h-T,T//2):
    for x in range(0,w-T,T//2):
        if inner[y:y+T,x:x+T].mean()<0.98: continue
        win=cv2.createHanningWindow((T,T),cv2.CV_32F)
        (dx,dy),r=cv2.phaseCorrelate(hs[y:y+T,x:x+T],hn[y:y+T,x:x+T],win)
        if r>0.1: pts.append((x+T/2,y+T/2)); sh.append((dx,dy))
pts=np.array(pts); sh=np.array(sh); print("tiles",len(pts),"median shift px",np.round(np.median(sh,0),2))
U0,U1,V0,V1=pts[:,0].min()/w,pts[:,0].max()/w,pts[:,1].min()/h,pts[:,1].max()/h
des=lambda U,V: np.column_stack([np.ones(len(U)),U,V,U*U,U*V,V*V])
keep=np.linalg.norm(sh-np.median(sh,0),axis=1)<8*s+3
for it in range(3):
    A=des(pts[keep,0]/w,pts[keep,1]/h)
    cx=np.linalg.lstsq(A,sh[keep,0],rcond=None)[0]; cy=np.linalg.lstsq(A,sh[keep,1],rcond=None)[0]
    Af=des(pts[:,0]/w,pts[:,1]/h); r=np.hypot(sh[:,0]-Af@cx,sh[:,1]-Af@cy); keep=r<max(3*np.median(r[keep]),0.5)
print("kept",keep.sum(),"residual px",round(float(np.median(r[keep])),2))
gx,gy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
U=np.clip(gx/w,U0,U1); V=np.clip(gy/h,V0,V1)                 # no extrapolation outside the tiles
B=lambda k: k[0]+k[1]*U+k[2]*V+k[3]*U*U+k[4]*U*V+k[5]*V*V
fx=(gx+B(cx)).astype(np.float32); fy=(gy+B(cy)).astype(np.float32); del U,V,gx,gy
print("shift range px",round(float(np.abs(fx-np.arange(w)).max()),1))
N=np.clip(np.nan_to_num(remap3(N,fx,fy,cv2.INTER_LANCZOS4)),0,1); valid=cv2.remap(valid,fx,fy,cv2.INTER_LINEAR,borderValue=0); del fx,fy
# colour-match the Sony sky to the Nikon look: per-channel quantile mapping on the overlap, then a smooth
# large-scale correction (normalised convolution of the residual, so it extends into the fill area)
ov=((cv2.erode(valid,np.ones((int(80*s)|1,)*2,np.uint8))>0.99)&(ga[...,0]<0.01))
q=np.linspace(0.5,99.5,100)
for c in range(3):
    a=cv2.GaussianBlur(Sy[...,c],(0,0),1.5*s)[ov][::7]; b=cv2.GaussianBlur(N[...,c],(0,0),1.5*s)[ov][::7]
    Sy[...,c]=np.interp(Sy[...,c],np.percentile(a,q),np.percentile(b,q))
sig=150*s; mo=ov.astype(np.float32)
for c in range(3):
    d=(cv2.GaussianBlur(N[...,c],(0,0),6*s)-cv2.GaussianBlur(Sy[...,c],(0,0),6*s))*mo
    corr=cv2.GaussianBlur(d,(0,0),sig)/np.maximum(cv2.GaussianBlur(mo,(0,0),sig),1e-3)
    far=cv2.GaussianBlur(mo,(0,0),sig)<0.02; corr[far]=np.median(d[ov])
    Sy[...,c]=np.clip(Sy[...,c]+corr,0,1)
m=cv2.GaussianBlur(cv2.erode(valid,np.ones((int(80*s)|1,)*2,np.uint8)),(0,0),110*s)[...,None]
sky=N*m+Sy*(1-m); del N,Sy
np.save(OUT+f"_tmp_{name}_meta.npy",np.array([bx0,by0,bx1,by1,s]))
tifffile.imwrite(OUT+f"_tmp_{name}_sky.tif",sky.astype(np.float32),photometric="rgb")
tifffile.imwrite(OUT+f"_tmp_{name}_ground.tif",G.astype(np.float32),photometric="rgb",extrasamples=["unassalpha"])
comp=sky*(1-ga)+G[...,:3]*ga
cv2.imwrite(OUT+f"_tmp_{name}_preview.jpg",(cv2.resize(comp,(int(w*1600/max(w,h)),int(h*1600/max(w,h))),interpolation=cv2.INTER_AREA)[...,::-1]*255).astype(np.uint8),[cv2.IMWRITE_JPEG_QUALITY,90])
print("size",w,h,"done")
