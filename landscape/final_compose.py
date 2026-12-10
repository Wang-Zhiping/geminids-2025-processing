# final: own Ha x2 sky (star-reduced, LOOK) + meteors (linear, added through the same LOOK curve) + ground (LOOK RGBA)
import json, sys, numpy as np, tifffile, cv2, subprocess
M="/data/meteor_work/"; W=M+"work_finals/"; D=M+"claude_sony/sky/meteors_A_ref2302/"; O=M+"output/索尼广角_尼康Hα混合/"
X="sony_A_2251-0134_ref2302_d4_ha_x2"; WD="/data/code/astro-sky-processing/pipeline/"
lj=json.load(open(W+X+"_LOOK_f32.json")); lo=np.array(lj["black_point_rgb"],np.float32); span=float(lj["span"])
look=lambda a: np.arcsinh(np.clip((a-lo)/span,0,None)*30)/np.arcsinh(30)
lin=np.nan_to_num(tifffile.imread(W+X+"_linear_f32.tif")[...,:3].astype(np.float32))
sky=tifffile.imread(W+X+"_starred_LOOK_f32.tif")[...,:3].astype(np.float32)
g=cv2.imread(W+"sony_A_ground_2251-0134_for_sony_A_2251-0134_ref2302_fixed_16bit.png",cv2.IMREAD_UNCHANGED)[...,[2,1,0,3]].astype(np.float32)/65535
base=look(lin)
for v,tag in [("true","真实位置"),("moved","平移后")]:
    met=tifffile.imread(D+f"A2302_{v}_meteors_linear_f32.tif").astype(np.float32)
    n=len(set(x[0] for x in json.load(open(D+f"list_{v}.json"))))
    out=np.nan_to_num(sky)+(look(lin+met)-base)
    out=out*(1-g[...,3:])+g[...,:3]*g[...,3:]
    f=W+f"{X}_starred_meteors_{v}_ground_LOOK_f32.tif"; tifffile.imwrite(f,out.astype(np.float32),photometric="rgb")
    subprocess.run([sys.executable,WD+"deliver_look.py","--look",f,"--out",O+f"6_最终_索尼+自己Hα×2_缩星_流星{tag}{n}颗_地景_A段2251-0134_参考2302"],check=True,cwd=WD)
    print(v,n)
