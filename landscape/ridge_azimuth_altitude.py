import json, sys, numpy as np
from datetime import datetime, timezone, timedelta
sys.path.insert(0,"/Volumes/DATA/code/astro-sky-processing/pipeline"); import meteor_composite as mc
M="/Volumes/My Passport/meteor_work/"; S=M+"claude_sony/"; P="/Volumes/My Passport/meteor_work/work_finals/临时目录备份_scratchpad/"
LN=json.load(open(M+"sky_tmp_nikon_0242_0404/canvas.json"))["lens"]; FN,CXN,CYN=2*LN["focal_px"],2*LN["cx"]+0.5,2*LN["cy"]+0.5
gN=np.load(M+"claude_nikon_composite/geometry.npz"); RN=dict(zip([str(x) for x in gN["names"]],gN["R"]))
cr={k:np.array(v) for k,v in json.load(open(S+"composite_16mm/cross_R.json"))["R"].items()}
gS=np.load(S+"composite_16mm/geometry.npz"); RS0=dict(zip([str(x) for x in gS["names"]],gS["R"]))
toC=np.load(P+"RcelA.npy").T@RS0["WZP09664"].T@RS0["WZP09398"]@cr["WZP09398"].T
exN=json.load(open(M+"claude_nikon_composite/exif.json"))
print("pole check (should be unit z in celestial):",np.round(toC@(toC.T@np.array([0,0,1.])),3), "det",round(float(np.linalg.det(toC)),3))
def radec(name,pts):
    mc.set_lens(LN["k1"],LN["k2"]); v=mc.to_vec(np.asarray(pts,float),FN,CXN,CYN); c=(toC@(RN[name]@v.T)).T
    return np.degrees(np.arctan2(c[:,1],c[:,0]))%360, np.degrees(np.arcsin(c[:,2]))
def altaz(ra,dec,t_utc,lat=46.55,lon=7.90):
    jd=t_utc.timestamp()/86400+2440587.5; T=(jd-2451545)/36525
    gmst=(280.46061837+360.98564736629*(jd-2451545)+0.000387933*T*T)%360; ha=np.radians(gmst+lon-ra); d=np.radians(dec); la=np.radians(lat)
    alt=np.arcsin(np.sin(d)*np.sin(la)+np.cos(d)*np.cos(la)*np.cos(ha)); az=np.arctan2(-np.cos(d)*np.sin(ha),np.sin(d)*np.cos(la)-np.cos(d)*np.sin(la)*np.cos(ha))
    return np.degrees(alt),np.degrees(az)%360
skA=np.load(M+"landscape_layers/nikon_2118_2252_skyline_rows.npy"); skC=np.load(M+"landscape_layers/nikon_0428_0444_skyline_rows.npy")
for seg,name,sk in [("A 21:18",json.load(open(M+"landscape_layers/nikon_2118_2252_info.json"))["frames"][0][:8],skA),("C 04:28",json.load(open(M+"landscape_layers/nikon_0428_0444_info.json"))["frames"][0][:8],skC)]:
    if name not in RN: name=min(RN,key=lambda k:abs(int(k[4:])-int(name[4:])))
    t=datetime.fromisoformat(exN[name][0]).replace(tzinfo=timezone(timedelta(hours=1)))-timedelta(seconds=3508)
    cols=np.arange(100,6034,500); pts=np.column_stack([cols,sk[cols]])
    ra,dec=radec(name,pts); alt,az=altaz(ra,dec,t.astimezone(timezone.utc))
    # sanity: image-centre star field
    print(seg,name,"true time CET",t.strftime("%H:%M"))
    for c,r,a,z in zip(cols,sk[cols],alt,az): print(f"   col {c:5d} skyline row {int(r):5d}  az {z:6.1f}  alt {a:5.1f}")
