import json,os,collections,numpy as np
T="/data/meteor_work/claude_sony/sky/metdet_compare/"; P="/data/meteor_work/scratch/"
sets=json.load(open(T+"sets.json")); res=json.load(open(T+"metdet_result.json"))["results"]
F={r["name"]:r for r in json.load(open(P+"features.json"))}
seg={d["name"]:d["seg"] for d in json.load(open(P+"rescanA.json"))+json.load(open(P+"rescan_nikon.json"))}
md=collections.defaultdict(list)
for r in res:
    n=os.path.basename(r["img_filename"])[:-4]
    for b,c,p in zip(r["boxes"],r["preds"],r["prob"]): md[n].append((c,float(p),b,r["img_size"]))
def hit(n,onseg=True):
    met=[x for x in md[n] if x[0]=="METEOR"]
    if not met or not onseg or n not in seg: return bool(met)
    W=met[0][3][0]; s=np.array(seg[n])*W/1600; mx,my=(s[0]+s[2])/2,(s[1]+s[3])/2
    return any(b[0]-50<=mx<=b[2]+50 and b[1]-50<=my<=b[3]+50 for _,_,b,_ in met)
rows=[]
for n,g in sets.items():
    r=F.get(n); geminid=None
    if g=="known_meteor": truth=1; geminid=r["off"]<3
    elif g=="my_new": truth=r["label_user"]; geminid=truth==1
    elif g=="known_trail": truth=0
    else: truth=0
    mine = bool(r and r["rule"] and r["p_knn"]>=0.5) if g!="no_candidate" else False
    rows.append(dict(n=n,g=g,truth=truth,gem=bool(geminid),mine=mine,md_any=hit(n,False),md=hit(n)))
def score(key,pos):
    tp=sum(r[key] and pos(r) for r in rows); fp=sum(r[key] and not pos(r) for r in rows); fn=sum((not r[key]) and pos(r) for r in rows)
    return f"TP {tp:3d} FP {fp:3d} FN {fn:3d}  precision {tp/max(1,tp+fp):.2f}  recall {tp/max(1,tp+fn):.2f}"
print("=== task: Geminid meteor (truth = known Geminid + user-confirmed new)")
for k in ("mine","md","md_any"): print(f"{k:7s}",score(k,lambda r:r["gem"]))
print("=== task: any meteor")
for k in ("mine","md","md_any"): print(f"{k:7s}",score(k,lambda r:r["truth"]==1))
print("=== per group: MetDetPy METEOR-on-streak rate / any METEOR")
for g in ("known_meteor","my_new","known_trail","no_candidate"):
    sub=[r for r in rows if r["g"]==g]; print(f"{g:13s} n={len(sub):3d}  md_on_streak {sum(r['md'] for r in sub):3d}  md_any {sum(r['md_any'] for r in sub):3d}  mine {sum(r['mine'] for r in sub):3d}")
print("class counts",collections.Counter(c for v in md.values() for c,_,_,_ in v))
json.dump(rows,open(T+"compare_rows.json","w"))
print("MetDetPy METEOR in no_candidate frames:",[r["n"] for r in rows if r["g"]=="no_candidate" and r["md_any"]])
print("MetDetPy METEOR in known_trail:",[r["n"] for r in rows if r["g"]=="known_trail" and r["md_any"]])
print("MetDetPy misses on Geminids:",len([r for r in rows if r["gem"] and not r["md"]]))
