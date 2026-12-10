import numpy as np, cv2, tifffile, json
M="/Volumes/My Passport/meteor_work/"; P="/Volumes/My Passport/meteor_work/work_finals/临时目录备份_scratchpad/"
d6=tifffile.imread(M+"output/尼康_View2加宽_版本对比/6_流星层_尼康+索尼_16bit_PS版.tif").astype(np.float32)/65535
old=np.load(P+"nkmet_old.npy"); new=np.load(P+"nkmet_new.npy")
S=tifffile.imread(M+"work_finals/user_nikon_psb_merged_16bit.tif").astype(np.float32)/65535
# 1) linear (Sony-2302 units) -> layer-6 display, per channel, on pixels where both exist (blur both a little: 1-2 px misregistration)
b=lambda x: cv2.GaussianBlur(x,(0,0),2.0)
ob,db=b(old),b(d6); m=(ob.max(2)>0.004)&(db.max(2)>0.01)
print("fit px",m.sum())
fits=[]
for c in range(3):
    x=ob[...,c][m]; y=db[...,c][m]
    qs=np.quantile(x,np.linspace(0.02,0.995,25)); xs=[];ys=[]
    for a,bb in zip(qs[:-1],qs[1:]):
        s=(x>=a)&(x<bb)
        if s.sum()>50: xs.append(np.median(x[s])); ys.append(np.median(y[s]))
    fits.append((np.r_[0,xs],np.maximum.accumulate(np.r_[0,ys])))
    print(c,np.round(xs[::4],4),np.round(ys[::4],3))
np.savez(P+"nkmet_fit.npz",**{f"x{c}":fits[c][0] for c in range(3)},**{f"y{c}":fits[c][1] for c in range(3)})
def todisp(L):
    out=np.empty_like(L)
    for c in range(3):
        xs,ys=fits[c]; sl=(ys[-1]-ys[-4])/(xs[-1]-xs[-4])
        out[...,c]=np.where(L[...,c]>xs[-1],ys[-1]+(L[...,c]-xs[-1])*sl,np.interp(L[...,c],xs,ys))
    return np.clip(out,0,1)
nd=todisp(new); od=todisp(old)
print("check have: fitted vs d6 flux ratio",float(od[m].sum()/d6[m].sum()))
# 2) how does layer 6 show up in the user's merged image?  excess over local background vs d6
bg=cv2.medianBlur((S*255).astype(np.uint8),31).astype(np.float32)/255
core=d6.max(2)>0.25
for c in range(3):
    e=1-(1-S[...,c][core])/(1-bg[...,c][core]); print("merged screen-excess / d6:",c,round(float(np.median(e/np.clip(d6[...,c][core],1e-3,None))),3))
np.save(P+"nkmet_newdisp.npy",nd.astype(np.float16))
tifffile.imwrite(P+"nkmet_newdisp_16.tif",(nd*65535+.5).astype(np.uint16),photometric="rgb")
v=np.clip(1-(1-S)*(1-nd),0,1); cv2.imwrite(P+"nkmet_prev.jpg",(cv2.resize(np.hstack([S,v]),(3000,895),interpolation=cv2.INTER_AREA)[...,::-1]*255).astype(np.uint8))
