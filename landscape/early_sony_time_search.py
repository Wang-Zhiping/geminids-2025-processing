# Sony early big-mountain camera (WZP08899-09191): at which time T (19:00-09:00) does the Nikon View2 sky fill its sky best?
import json, sys, numpy as np
from datetime import datetime
sys.path.insert(0,"/Volumes/DATA/code/astro-sky-processing/pipeline"); import meteor_composite as mc
from meteor_layer import pix_map
M="/Volumes/My Passport/meteor_work/"; S=M+"claude_sony/"; P="/Volumes/My Passport/meteor_work/work_finals/临时目录备份_scratchpad/"
LN=json.load(open(M+"sky_tmp_nikon_0242_0404/canvas.json"))["lens"]; LS=json.load(open(S+"composite_16mm/cross_R.json"))["lens"]
FN,CXN,CYN=2*LN["focal_px"],2*LN["cx"]+0.5,2*LN["cy"]+0.5; FS,CXS,CYS=2*LS["focal_px"],2*LS["cx"]+0.5,2*LS["cy"]+0.5
gN=np.load(M+"claude_nikon_composite/geometry.npz"); RN=dict(zip([str(x) for x in gN["names"]],gN["R"]))
cr={k:np.array(v) for k,v in json.load(open(S+"composite_16mm/cross_R.json"))["R"].items()}
gS=np.load(S+"composite_16mm/geometry.npz"); RS0=dict(zip([str(x) for x in gS["names"]],gS["R"]))
exS=json.load(open(S+"composite_16mm/exif.json")); t=lambda n: datetime.fromisoformat(exS[n][0]).timestamp()
toC=np.load(P+"RcelA.npy").T@RS0["WZP09664"].T@RS0["WZP09398"]@cr["WZP09398"].T
pole=toC.T@np.array([0,0,1.0]); rate=-np.radians(15.041)/3600
def rot(ax,a):
    K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]); return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
base="WZP09158"; Wf,Hf=7040,4688
def R_at(T): return rot(pole,-rate*(T-t(base)))@cr[base]
if __name__=="__main__":
    skyfrac=float(sys.argv[1]) if len(sys.argv)>1 else 0.55
    sky=np.zeros(((Hf+31)//32,(Wf+31)//32),bool); sky[:int(sky.shape[0]*skyfrac)]=True
    for hh in np.arange(19,33,0.25):
        T=datetime(2025,12,13).timestamp()+hh*3600
        RT=R_at(T)
        mc.set_lens(LS["k1"],LS["k2"])
        mx,my=pix_map(RN["NKO_6883"],RT,0,0,Wf,Hf,FS,CXS,CYS,step=32,src=dict(F=FN,CX=CXN,CY=CYN,k1=LN["k1"],k2=LN["k2"]))
        mx,my=mx[::32,::32][:sky.shape[0],:sky.shape[1]]+229,my[::32,::32][:sky.shape[0],:sky.shape[1]]
        inN=(mx>=0)&(mx<6750)&(my>=0)&(my<4028)
        ax,ay=pix_map(cr["WZP09398"],RT,0,0,Wf,Hf,FS,CXS,CYS,step=32)
        ax,ay=ax[::32,::32][:sky.shape[0],:sky.shape[1]],ay[::32,::32][:sky.shape[0],:sky.shape[1]]
        inA=(ax>=0)&(ax<Wf)&(ay>=0)&(ay<Hf)
        print("%05.2f  nikon %5.1f%%  nikon+sonyA %5.1f%%"%(hh%24,100*(inN&sky).sum()/sky.sum(),100*((inN|inA)&sky).sum()/sky.sum()))
