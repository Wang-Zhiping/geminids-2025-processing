import json,sys,numpy as np
sys.path.insert(0,"/data/code/astro-sky-processing/pipeline/")
import meteor_composite as mc
D="/data/meteor_work/claude_sony/sky/meteors_A_ref2302/"; P="/data/meteor_work/scratch/"
L=json.load(open(D+"canvas.json"))["lens"]; mc.set_lens(L["k1"],L["k2"]); F,CX,CY=2*L["focal_px"],2*L["cx"]+0.5,2*L["cy"]+0.5
Rt=np.load(P+"RcelA.npy"); s=4
GX,GY=np.meshgrid(np.arange(s/2,7040,s),np.arange(s/2,4688,s)); v=mc.to_vec(np.column_stack([GX.ravel(),GY.ravel()]),F,CX,CY)
c=(Rt.T@v.T).T; ra=np.degrees(np.arctan2(c[:,1],c[:,0]))%360; dec=np.degrees(np.arcsin(np.clip(c[:,2],-1,1)))
np.save(P+"ha_ra.npy",ra.reshape(GX.shape).astype(np.float32)); np.save(P+"ha_dec.npy",dec.reshape(GX.shape).astype(np.float32))
# sanity: Betelgeuse RA 88.79 Dec 7.41 -> pixel
b=np.array([np.cos(np.radians(7.41))*np.cos(np.radians(88.79)),np.cos(np.radians(7.41))*np.sin(np.radians(88.79)),np.sin(np.radians(7.41))])
print("Betelgeuse at canvas px",mc.to_pix((Rt@b)[None],F,CX,CY)); print(GX.shape)
