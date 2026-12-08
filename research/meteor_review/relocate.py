# meteors whose true position is (partly) outside the 23:02 frame: rotate about the radiant axis into the frame
# (same distance to the radiant = same foreshortening, still pointing back to the radiant)
import json, glob, sys, numpy as np, cv2
sys.path.insert(0,"/data/code/astro-sky-processing/pipeline/")
import meteor_composite as mc
M="/data/meteor_work/"; S=M+"claude_sony/"; D=S+"sky/meteors_A_ref2302/"; P="/data/meteor_work/scratch/"
cv=json.load(open(D+"canvas.json")); LC=cv["lens"]; FC,CXC,CYC=2*LC["focal_px"],2*LC["cx"]+0.5,2*LC["cy"]+0.5
W,H=7040,4688
gS=np.load(S+"composite_16mm/geometry.npz"); RS=dict(zip([str(x) for x in gS["names"]],gS["R"]))
cr=json.load(open(S+"composite_16mm/cross_R.json")); Rref=np.array(cr["R"]["WZP09398"])
Rt=np.load(P+"RcelA.npy")
def uv(ra,de): ra,de=np.radians(ra),np.radians(de); return np.array([np.cos(de)*np.cos(ra),np.cos(de)*np.sin(ra),np.sin(de)])
rad_can=RS["WZP09398"].T@RS["WZP09664"]@Rt@uv(112.3,32.5); rad_ch=Rref@rad_can     # radiant in the Nikon chain
al=cv2.imread(M+"landscape_layers/sony_A_ground_2251-0134_alpha16.png",cv2.IMREAD_UNCHANGED).astype(np.float32)/65535
def rot(axis,a):
    K=np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]]); return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
drop=set(json.load(open(D+"drop.json")))
sets=[("composite_16mm",S+"composite_16mm/cross_R.json"),("composite_16p7mm",S+"composite_16p7mm/cross_R.json"),("composite_16p8mm",S+"composite_16p8mm/cross_R.json"),("nikon",None)]
gN=np.load(M+"claude_nikon_composite/geometry.npz"); RN=dict(zip([str(x) for x in gN["names"]],gN["R"])); LN=json.load(open(M+"calibration/lens_nikon.json"))
placed=[]   # midpoints already used, to spread the moved meteors
inside_pieces={}
for d in ["sony","nikon","other_sony16","other_sony16p7","other_sony16p8","other_nikon"]:
    for p in glob.glob(D+d+"/pieces/*.json"):
        m=json.load(open(p))
        if m.get("ok"): inside_pieces[m["name"]]=m
out={}; report=[]
for w,crp in sets:
    if crp: c=json.load(open(crp)); Rm=c["R"]; L=c["lens"]; meteors=[str(x) for x in np.load(S+w+"/geometry.npz")["meteors"]]; cache=S+w+"/cache/"
    else: Rm={k:v.tolist() for k,v in RN.items()}; L=LN; meteors=[str(x) for x in gN["meteors"]]; cache=M+"claude_nikon_composite/cache/"
    f,cx,cy=L["focal_px"],L["cx"],L["cy"]
    for n in meteors:
        if n in drop or n not in Rm: continue
        try: st=json.loads(str(np.load(cache+n+"_layer.npz")["streaks"]))
        except Exception: continue
        if not st: continue
        mc.set_lens(L["k1"],L["k2"])
        pts=np.array([q for s in st for q in (s["p1"],s["p2"])],float)
        v=mc.to_vec(pts,f,cx,cy); wch=(np.array(Rm[n])@v.T).T
        # radiant consistency of the longest streak
        s0=max(st,key=lambda s:s["length"]); i0=st.index(s0); e=wch[2*i0:2*i0+2]
        nr=np.cross(e[0],e[1]); nr/=np.linalg.norm(nr); off=np.degrees(np.arcsin(abs(nr@rad_ch)))
        if off>2.5: continue
        mc.set_lens(LC["k1"],LC["k2"])
        def proj(Q):
            u=(Rref.T@(Q@wch.T)).T
            if (u[:,2]<0.2).any(): return None
            return mc.to_pix(u,FC,CXC,CYC)
        p0=proj(np.eye(3)); mg=150
        def ok(pp):
            if pp is None: return False
            if not ((pp[:,0]>mg)&(pp[:,0]<W-mg)&(pp[:,1]>mg)&(pp[:,1]<H-mg)).all(): return False
            for q in np.linspace(pp[0],pp[1],12):
                if al[int(q[1]),int(q[0])]>0.05: return False
            return True
        fully_in = ok(p0) and n in inside_pieces and not inside_pieces[n].get("partly_outside")
        if fully_in: continue
        best=None
        for a in sorted(np.radians(np.arange(-180,181,1.0)),key=abs):
            Q=rot(rad_ch,a); pp=proj(Q)
            if not ok(pp): continue
            mid=pp.mean(0)
            if any(np.hypot(*(mid-q))<350 for q in placed): continue
            best=(a,Q,mid); break
        if best is None: report.append((n,"no place")); continue
        placed.append(best[2]); out.setdefault(w,{})[n]=(best[1]@np.array(Rm[n])).tolist()
        report.append((n,round(float(np.degrees(best[0])),1),best[2].round().tolist()))
for w,R in out.items():
    base=json.load(open(D+("cross_all_nikon.json" if w=="nikon" else f"cross_all_{w}.json")))
    base["R"]=R; json.dump(base,open(D+f"cross_moved_{w}.json","w"))
json.dump(report,open(D+"moved_report.json","w"),indent=1)
print({w:len(R) for w,R in out.items()}); print(report)
