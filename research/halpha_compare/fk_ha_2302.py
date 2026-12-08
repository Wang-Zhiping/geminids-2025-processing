# Version 2: H-alpha only from the Finkbeiner (2003) all-sky map, added to the 23:02 Sony stack (R channel), x1/x2/x3
import json,sys,numpy as np,cv2,tifffile,subprocess
sys.path.insert(0,"/data/code/astro-sky-processing/pipeline/")
import meteor_composite as mc
M="/data/meteor_work/"; S=M+"claude_sony/"; P="/data/meteor_work/scratch/"; O=M+"reference_halpha/"
L=M+"sky_layers/"; W=M+"work_finals/"; D=M+"output/索尼广角_尼康Hα混合/"; X="sony_A_2251-0134_ref2302"; CN="A段2251-0134_参考2302"
mode=sys.argv[1]
if mode=="radec":                                    # astro-post env: RA/Dec of the 23:02 canvas (quarter res)
    cv=json.load(open(S+"sky/meteors_A_ref2302/canvas.json")); Lz=cv["lens"]; mc.set_lens(Lz["k1"],Lz["k2"]); F,CX,CY=2*Lz["focal_px"],2*Lz["cx"]+0.5,2*Lz["cy"]+0.5
    g=np.load(S+"composite_16mm/geometry.npz"); R=dict(zip([str(x) for x in g["names"]],g["R"])); A_=R["WZP09398"].T@R["WZP09664"]@np.load(P+"RcelA.npy")
    GX,GY=np.meshgrid(np.arange(2,7040,4.0),np.arange(2,4688,4.0)); v=mc.to_vec(np.column_stack([GX.ravel(),GY.ravel()]),F,CX,CY); c=(A_.T@v.T).T
    np.save(P+"r2302_ra.npy",(np.degrees(np.arctan2(c[:,1],c[:,0]))%360).reshape(GX.shape).astype(np.float32)); np.save(P+"r2302_dec.npy",np.degrees(np.arcsin(np.clip(c[:,2],-1,1))).reshape(GX.shape).astype(np.float32))
elif mode=="sample":                                 # tool env (astropy): Finkbeiner on that grid
    from astropy.io import fits; from astropy.coordinates import SkyCoord; import astropy.units as u; from astropy_healpix import HEALPix
    d=fits.open(O+"lambda_halpha_fwhm06_0512.fits")[1].data.field(0).ravel().astype(np.float64)
    ra,dec=np.load(P+"r2302_ra.npy"),np.load(P+"r2302_dec.npy"); gc=SkyCoord(ra=ra.ravel()*u.deg,dec=dec.ravel()*u.deg,frame="icrs").galactic
    np.save(P+"fk_on_2302.npy",HEALPix(nside=512,order="nested").interpolate_bilinear_lonlat(gc.l,gc.b,d).reshape(ra.shape).astype(np.float32))
elif mode=="blend":                                  # astro-post env
    B=L+X+"_sky_starcal_bgfree_d4"; sky=tifffile.imread(B+"_linear_f32.tif").astype(np.float32)
    fk=np.load(P+"fk_on_2302.npy"); kR=json.load(open(O+"Hα对比_数值.json"))["scale_R_per_unit"]   # Rayleigh per unit of the Sony-scaled H-alpha layer
    base=float(np.percentile(fk,5)); ha=cv2.resize(np.clip(fk-base,0,None)/kR,(sky.shape[1],sky.shape[0]),interpolation=cv2.INTER_CUBIC).astype(np.float32)
    ha=np.clip(ha,0,None); print("R per unit",kR,"baseline R",base,"Ha p50/p99 (Sony units)",np.percentile(ha,[50,99]),"sky R p50",np.median(sky[...,0]))
    v=ha.copy(); prev=(np.clip(v/np.percentile(v,99.7),0,1)**0.5*255).astype(np.uint8)
    cv2.imwrite(D+f"5_Hα层_仅Finkbeiner巡天_{CN}.jpg",cv2.resize(prev,(1760,1172),interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,90])
    tifffile.imwrite(W+X+"_fk_ha_layer_linear_f32.tif",ha)
    W0="/data/code/astro-sky-processing/pipeline/"
    for gn in (1,2,3):
        out=sky.copy(); out[...,0]+=gn*ha; f=W+f"{X}_fk_ha_x{gn}_linear_f32.tif"; tifffile.imwrite(f,out,photometric="rgb"); del out
        subprocess.run([sys.executable,W0+"export_look.py","--sky",f,"--look-from",B+"_LOOK_f32.json"],check=True,cwd=W0)
        subprocess.run([sys.executable,W0+"deliver_look.py","--look",f.replace("_linear_f32.tif","_LOOK_f32.tif"),"--out",D+f"5_混合_索尼+Finkbeiner巡天Hα×{gn}_{CN}"],check=True,cwd=W0)
    print("done")
