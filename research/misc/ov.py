import sys, json, os, numpy as np
sys.path.insert(0, os.getcwd())
import meteor_composite as mc, sony_to_nikon as sn
M="/data/meteor_work"; W2=sys.argv[1]
RS,LS,exS=sn.load_work(W2, W2+"/lens.json"); RD,LD,exD=sn.load_work(M+"/claude_nikon_composite", M+"/claude_nikon_composite/lens.json")
VD=sn.vecs(np.load(M+"/claude_nikon_composite/cache/NKO_6883_stars.npy"),LD,300)
g=np.load(W2+"/geometry.npz"); 
for s in [str(x) for x in g["meteors"]][::3]:
    l=np.load(f"{W2}/cache/{s}_layer.npz"); st=l["stars"]; VS=sn.vecs(st,LS,500)
    Rx,info=sn.cross_match(VD,VS,2.5/LS["focal_px"], n_tri_s=200)
    # where do Sony frame corners/centre land in Nikon ref pixels
    pts=np.array([[LS["cx"],LS["cy"]],[0,0],[2*LS["cx"],2*LS["cy"]]])
    mc.set_lens(LS["k1"],LS["k2"]); v=mc.to_vec(pts,LS["focal_px"],LS["cx"],LS["cy"]); u=(Rx@v.T).T
    mc.set_lens(LD["k1"],LD["k2"]); p=mc.to_pix(u,LD["focal_px"],LD["cx"],LD["cy"])
    streaks=json.loads(str(l["streaks"])); mid=np.mean([np.add(q["p1"],q["p2"])/2 for q in streaks],0) if streaks else None
    print(s, info.get("n"), info.get("hyp_n"), "sony centre->nikon half px", np.round(p[0]), "meteor mid sony half px", mid)
