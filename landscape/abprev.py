import sys, json, numpy as np, cv2
sys.path.insert(0,"."); import meteor_composite as mc
S="/data/meteor_work/scratch/"; M="/data/meteor_work/"; O=M+"output/索尼广角_尼康Hα混合/"
W,H=7040,4688; pad=float(sys.argv[1]); out=sys.argv[2]
LA=json.load(open(M+"claude_sony/sky/tmp_A2/canvas.json"))["lens"]; LB=json.load(open(M+"claude_sony/sky/tmp_B2/canvas.json"))["lens"]
RA,RB=np.load(S+"RcelA.npy"),np.load(S+"RcelB.npy")
skyA=cv2.imread(O+"1_索尼原图_A段2251-0134.jpg").astype(np.float32)/255
skyB=cv2.imread(O+"2_索尼原图_B段0309-0405无月.jpg").astype(np.float32)/255
gB=cv2.imread(O+"地景_B_ground_moon_0405-0615_16bit_PS版.png",cv2.IMREAD_UNCHANGED).astype(np.float32)/65535
CW,CH=int(W*(1+2*pad)),int(H*(1+2*pad)); s=2400/CW; ow,oh=2400,int(CH*s)
X,Y=np.meshgrid((np.arange(ow)+0.5)/s-pad*W,(np.arange(oh)+0.5)/s-pad*H)
F=2*LB["focal_px"]; CX,CY=2*LB["cx"]+0.5,2*LB["cy"]+0.5
# equidistant (fisheye-like) projection: angle from the optical axis grows linearly with radius, no stretch at wide angles
dx,dy=(X-CX)/F,(Y-CY)/F; th=np.hypot(dx,dy); ph=np.arctan2(dy,dx)
v=np.dstack([np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)]).reshape(-1,3)
c=(RB.T@v.T).T
def tanmax(L):                 # undistorted radius of the frame corner, by inverting the (monotonic) forward model
    f=2*L["focal_px"]; rdc=np.hypot(max(2*L["cx"]+0.5,W-2*L["cx"]-0.5),max(2*L["cy"]+0.5,H-2*L["cy"]-0.5))/f
    r=np.linspace(0,4,400001); rd=r*(1+L["k1"]*r*r+L["k2"]*r**4)
    good=np.cumprod(np.diff(rd,prepend=-1)>0).astype(bool)
    return r[good&(rd<=rdc)].max()
def sample(img,L,R):
    u=(R@c.T).T; t=np.hypot(u[:,0],u[:,1])/np.maximum(u[:,2],1e-6)
    ok=(u[:,2]>0.2)&(t<tanmax(L)*1.01)
    mc.set_lens(L["k1"],L["k2"]); p=mc.to_pix(np.where(ok[:,None],u,[0,0,1]),2*L["focal_px"],2*L["cx"]+0.5,2*L["cy"]+0.5).astype(np.float32)
    k=img.shape[1]/W; f=min(1,3*s/k); sm=cv2.resize(img,None,fx=f,fy=f,interpolation=cv2.INTER_AREA)
    mx=(p[:,0]*k*f).reshape(oh,ow); my=(p[:,1]*k*f).reshape(oh,ow)
    o=cv2.remap(sm,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    val=ok.reshape(oh,ow)&(mx>=0)&(my>=0)&(mx<sm.shape[1]-1)&(my<sm.shape[0]-1)
    return o,val,p[:,0].reshape(oh,ow),p[:,1].reshape(oh,ow)
def textured(x,val):           # real star field: has fine structure (drops flat fill / black masks)
    gg=x.mean(2); hp=np.abs(gg-cv2.GaussianBlur(gg,(0,0),2)); e=cv2.GaussianBlur(hp,(0,0),6)
    return val&(cv2.GaussianBlur(gg,(0,0),4)>0.03)
def peaks(x,val,n=400):
    gg=x.mean(2); gg=gg-cv2.GaussianBlur(gg,(0,0),6); gg[~val]=0; m=cv2.dilate(gg,np.ones((7,7)))
    ys,xs=np.nonzero((gg==m)&(gg>0)); o=np.argsort(-gg[ys,xs])[:n]; return np.column_stack([xs[o],ys[o]]).astype(float)
def cel(pts):
    Xc=pts[:,0]/s-pad*W; Yc=pts[:,1]/s-pad*H; dx,dy=(Xc-CX)/F,(Yc-CY)/F; th=np.hypot(dx,dy); ph=np.arctan2(dy,dx)
    vv=np.column_stack([np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)]); return (RB.T@vv.T).T
b0,vb0,_,_=sample(skyB,LB,RB)
for it in range(3):
    a0,va0,_,_=sample(skyA,LA,RA)
    pa,pb=peaks(a0,va0&vb0),peaks(b0,va0&vb0)
    d=np.linalg.norm(pa[:,None]-pb[None],axis=2); j=d.argmin(1); ok=d[np.arange(len(pa)),j]<(12 if it else 40)
    ca,cb=cel(pa[ok]),cel(pb[j[ok]])
    Rc=mc.kabsch(ca,cb); RA=RA@Rc
    print("iter",it,"pairs",ok.sum(),"median px",round(float(np.median(d[np.arange(len(pa)),j][ok])),1))
a,va,_,_=sample(skyA,LA,RA); b,vb,bx,by=sample(skyB,LB,RB); g,vg,_,_=sample(gB,LB,RB)
vb&=(bx>0.09*W)&(by>0.05*H)          # B: drop the smeared left strip and the top band
va=textured(a,va); vb=textured(b,vb)
va=cv2.morphologyEx(va.astype(np.uint8),cv2.MORPH_OPEN,np.ones((9,9),np.uint8)); vb=cv2.morphologyEx(vb.astype(np.uint8),cv2.MORPH_OPEN,np.ones((9,9),np.uint8))
wa=np.minimum(cv2.distanceTransform(va,cv2.DIST_L2,5)/60,1); wb=np.minimum(cv2.distanceTransform(vb,cv2.DIST_L2,5)/60,1)
both=(wa>0.5)&(wb>0.5); print("overlap %",round(100*both.mean(),1),"A only",round(100*((wa>0)&(wb==0)).mean(),1),"B only",round(100*((wb>0)&(wa==0)).mean(),1))
for ch in range(3):           # match A to B by background level and spread in the overlap
    A_,B_=a[...,ch][both],b[...,ch][both]
    ga=(np.percentile(B_,90)-np.percentile(B_,10))/(np.percentile(A_,90)-np.percentile(A_,10)+1e-6)
    a[...,ch]=np.clip((a[...,ch]-np.median(A_))*ga+np.median(B_),0,1); print("ch",ch,"gain",round(ga,3))
dbg=np.hstack([a*(va>0)[...,None],b*(vb>0)[...,None]]); cv2.imwrite(S+"ab_dbg.jpg",(cv2.resize(np.clip(dbg,0,1),None,fx=0.5,fy=0.5)*255).astype(np.uint8))
wa=wa*(1-wb)                  # preview: B on top, A only fills where B has no sky (no double stars from the rough alignment)
sky=(a*wa[...,None]+b*wb[...,None])/np.maximum(wa+wb,1e-6)[...,None]
al=g[...,3]*vg
comp=sky*(1-al[...,None])+g[...,:3]*al[...,None]
nz=np.nonzero(comp.sum(2)>0.02); y0,y1,x0,x1=nz[0].min(),nz[0].max(),nz[1].min(),nz[1].max()
comp=comp[y0:y1,x0:x1]; comp=np.clip(comp*1.25,0,1)
img=(np.clip(comp,0,1)*255).astype(np.uint8)
cv2.imwrite(out,img,[cv2.IMWRITE_JPEG_QUALITY,90]); print(img.shape)
