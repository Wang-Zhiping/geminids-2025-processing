import sys, json, numpy as np, cv2, tifffile
sys.path.insert(0, "."); import meteor_composite as mc
stk, canv, out = sys.argv[1:4]
cv=json.load(open(canv)); L=cv["lens"]; mc.set_lens(L["k1"],L["k2"])
F,CX,CY=2*L["focal_px"],2*L["cx"]+0.5,2*L["cy"]+0.5
x=np.nan_to_num(tifffile.imread(stk).astype(np.float32))[...,1]
k=7040/1600
seeds={"Aldebaran":((68.98,16.509),(1105,768)),"Betelgeuse":((88.793,7.407),(815,705)),"Sirius":((101.287,-16.716),(455,857)),
"Capella":((79.172,45.998),(1233,340)),"Alcyone":((56.871,24.105),(1335,765))}
def uv(ra,de):
    ra,de=np.radians(ra),np.radians(de); return np.array([np.cos(de)*np.cos(ra),np.cos(de)*np.sin(ra),np.sin(de)])
A=[];B=[]
for n,(c,(px,py)) in seeds.items():
    X,Y=int(px*k),int(py*k); r=60; win=cv2.GaussianBlur(x[Y-r:Y+r,X-r:X+r],(0,0),2)
    yy,xx=np.unravel_index(win.argmax(),win.shape); p=np.array([[X-r+xx,Y-r+yy]],float)
    d=mc.to_vec(p,F,CX,CY)[0]; B.append(d/np.linalg.norm(d)); A.append(uv(*c)); print(n,p[0])
A=np.array(A);B=np.array(B); U,S_,Vt=np.linalg.svd(B.T@A); Rt=U@np.diag([1,1,np.sign(np.linalg.det(U@Vt))])@Vt
print("resid deg",np.round(np.degrees(np.arccos(np.clip(np.sum((Rt@A.T).T*B,1),-1,1))),3)); np.save(out,Rt)
