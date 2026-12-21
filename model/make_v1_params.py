"""V1 fine params work/fit/V1_f{t} = C11_f{t} + de novo offsets set t (work/v1fine/offsets.tsv, from dnm_offsets.py offsets) on dbc7.
Run once on the login node (inline); make_v1ss_params.py checks V1ss against it."""
import json, csv
offs=list(csv.DictReader(open("work/v1fine/offsets.tsv"),delimiter="\t"))
for t in (0,1):
    p=json.load(open(f"work/fit/C11_f{t}/params.json"))
    assert (p["train"]["col"],p["train"]["val"])==("fold",t)
    w=[0.0]*42
    n=0
    for r in offs:
        if int(r["set"])==t:
            w[int(r["dbin"])*7+int(r["cls7"])]=float(r["off"]); n+=1
    assert n==35
    p["A"]["dbc7"]=w; p["spec"]["A"]["dbc7"]=[42,0.0]
    p["train"]["v1_offsets"]=f"work/v1fine/offsets.tsv set {t} (dbin 1-5 x cls7, K 20)"
    import os; os.makedirs(f"work/fit/V1_f{t}",exist_ok=True)
    json.dump(p,open(f"work/fit/V1_f{t}/params.json","w"))
print("ok")
