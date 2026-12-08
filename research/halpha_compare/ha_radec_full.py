# RA/Dec of every pixel of the A canvas (ref WZP09664), half resolution (2x2 px = ~2.1'), for the SHASSA mosaic
import json,sys,numpy as np
sys.path.insert(0,"/data/code/astro-sky-processing/pipeline/")
import meteor_composite as mc
D="/data/meteor_work/claude_sony/sky/meteors_A_ref2302/"; P="/data/meteor_work/scratch/"; O="/data/meteor_work/reference_halpha/"
L=json.load(open(D+"canvas.json"))["lens"]; mc.set_lens(L["k1"],L["k2"]); F,CX,CY=2*L["focal_px"],2*L["cx"]+0.5,2*L["cy"]+0.5
Rt=np.load(P+"RcelA.npy"); s=int(sys.argv[1]) if len(sys.argv)>1 else 1
GX,GY=np.meshgrid(np.arange(s/2,7040,s,dtype=np.float64),np.arange(s/2,4688,s,dtype=np.float64))
ra=np.empty(GX.shape,np.float32); dec=np.empty(GX.shape,np.float32)
for r0 in range(0,GX.shape[0],256):
    v=mc.to_vec(np.column_stack([GX[r0:r0+256].ravel(),GY[r0:r0+256].ravel()]),F,CX,CY); c=(Rt.T@v.T).T
    ra[r0:r0+256]=(np.degrees(np.arctan2(c[:,1],c[:,0]))%360).reshape(-1,GX.shape[1]); dec[r0:r0+256]=np.degrees(np.arcsin(np.clip(c[:,2],-1,1))).reshape(-1,GX.shape[1])
np.save(O+f"A_canvas_ra_s{s}.npy",ra); np.save(O+f"A_canvas_dec_s{s}.npy",dec); print(ra.shape,np.nanmin(dec),np.nanmax(dec))
