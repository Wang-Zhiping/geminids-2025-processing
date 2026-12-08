import sys, json, numpy as np, cv2, tifffile, itertools
sys.path.insert(0, "."); import meteor_composite as mc
M="/data/meteor_work/"
stk, canv = sys.argv[1], sys.argv[2]
cv=json.load(open(canv)); L=cv["lens"]; mc.set_lens(L["k1"],L["k2"])
F,CX,CY=2*L["focal_px"],2*L["cx"]+0.5,2*L["cy"]+0.5
x=np.nan_to_num(tifffile.imread(stk).astype(np.float32))[...,1]
s=cv2.resize(x,None,fx=0.25,fy=0.25,interpolation=cv2.INTER_AREA)
s=s-cv2.GaussianBlur(s,(0,0),15); s=cv2.GaussianBlur(s,(0,0),1.2)
mx=cv2.dilate(s,np.ones((25,25)))
ys,xs=np.nonzero((s==mx)&(s>0)); v=s[ys,xs]; o=np.argsort(-v)[:12]
pts=np.column_stack([xs[o],ys[o]])*4+1.5; flux=v[o]
cat={"Sirius":(101.287,-16.716),"Canopus":(95.99,-52.7),"Rigel":(78.634,-8.202),"Procyon":(114.825,5.225),
"Betelgeuse":(88.793,7.407),"Capella":(79.172,45.998),"Aldebaran":(68.98,16.509),"Pollux":(116.329,28.026),
"Castor":(113.65,31.888),"Bellatrix":(81.283,6.35),"Elnath":(81.573,28.607),"Alnilam":(84.053,-1.202),
"Alnitak":(85.19,-1.943),"Mintaka":(83.002,-0.299),"Saiph":(86.939,-9.67),"Adhara":(104.656,-28.972),
"Wezen":(107.098,-26.393),"Mirzam":(95.675,-17.956),"Alhena":(99.428,16.399),"Menkalinan":(89.882,44.947),
"Mirfak":(51.081,49.861),"Algol":(47.042,40.956),"Hamal":(31.793,23.462),"Regulus":(152.093,11.967),"Alphard":(141.897,-8.659),"Arneb":(83.183,-17.822)}
def uv(ra,de):
    ra,de=np.radians(ra),np.radians(de); return np.array([np.cos(de)*np.cos(ra),np.cos(de)*np.sin(ra),np.sin(de)])
names=list(cat); C=np.array([uv(*cat[n]) for n in names])
D=mc.to_vec(pts.astype(np.float64),F,CX,CY); D/=np.linalg.norm(D,axis=1)[:,None]
def kabsch(A,B):  # R with R@A_i ~ B_i
    U,S,Vt=np.linalg.svd(B.T@A); d=np.sign(np.linalg.det(U@Vt)); return U@np.diag([1,1,d])@Vt
best=(0,None)
for i,j in itertools.combinations(range(6),2):
    sd=np.arccos(np.clip(D[i]@D[j],-1,1))
    for a,b in itertools.permutations(range(len(names)),2):
        if abs(np.arccos(np.clip(C[a]@C[b],-1,1))-sd)>np.radians(0.6): continue
        Rt=kabsch(C[[a,b]],D[[i,j]])
        # third-vector consistency: use cross products
        A=np.vstack([C[a],C[b],np.cross(C[a],C[b])/np.linalg.norm(np.cross(C[a],C[b]))])
        B=np.vstack([D[i],D[j],np.cross(D[i],D[j])/np.linalg.norm(np.cross(D[i],D[j]))]); Rt=kabsch(A,B)
        P=(Rt@C.T).T; sc=0; m=[]
        for k in range(len(D)):
            ang=np.degrees(np.arccos(np.clip(P@D[k],-1,1))); q=ang.argmin()
            if ang[q]<0.5: sc+=1; m.append((k,q))
        if sc>best[0]: best=(sc,Rt,m)
sc,Rt,m=best
A=np.array([C[q] for k,q in m]); B=np.array([D[k] for k,q in m]); Rt=kabsch(A,B)
print("matched",sc,[(names[q],tuple(pts[k].astype(int))) for k,q in m])
res=[np.degrees(np.arccos(np.clip((Rt@C[q])@D[k],-1,1))) for k,q in m]; print("resid deg",np.round(res,3))
np.save(sys.argv[3],Rt)
