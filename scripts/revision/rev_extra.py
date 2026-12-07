import json, numpy as np, pandas as pd, itertools, sys
from sklearn.metrics import f1_score, confusion_matrix
REL="release_data/predictions"; LLM="faz4_llm"; MAIN=["tfidf","berturk","xlmr"]
def preds(m,d,s,gold=False):
    pre="predgold" if gold else "pred"
    if m in("berturk","xlmr"): return pd.read_parquet(f"{REL}/faz4_transformers/{pre}_{m}_{d}_s{s}.parquet").pred.values
    return pd.read_parquet(f"{REL}/tfidf/{pre}_{'tfidf100k' if d=='winvoker' else 'tfidf'}_{d}_s{s}.parquet").pred.values
def wf1(y,p,w,labels):
    cm=confusion_matrix(y,p,labels=labels,sample_weight=w).astype(float); f=[]
    for i in range(len(labels)):
        tp=cm[i,i]; f.append(0.0 if tp==0 else 2*tp/(cm[:,i].sum()+cm[i].sum()))
    return float(np.mean(f))
out={}
# (a) all four models on the same 2,000-item sample (seed 0)
for d in ["TMPR","TMRD","TRSAv1","winvoker"]:
    x=pd.read_parquet(f"out/splits/{d}_s0.parquet"); te=x[x.part=="test"]; lt=pd.read_parquet(f"{LLM}/{d}_test.parquet").set_index("idx")
    pos=te.index.get_indexer(lt.index); assert (pos>=0).all()
    y=te.label.values[pos]; cl=(te.clean_drop_reason.values[pos]=="")
    r={"n":len(pos),"n_clean":int(cl.sum()),"llm":[f1_score(y,lt.pred.values,average="macro"),f1_score(y[cl],lt.pred.values[cl],average="macro")]}
    for m in MAIN:
        p=preds(m,d,0)[pos]; r[m]=[f1_score(y,p,average="macro"),f1_score(y[cl],p[cl],average="macro")]
        r[m+"_fulltest_s0"]=f1_score(te.label.values,preds(m,d,0),average="macro")
    out[d]={k:([round(float(z),4) for z in v] if isinstance(v,list) else (round(float(v),4) if isinstance(v,float) else v)) for k,v in r.items()}
# (b) TMPR: label effect on pairwise differences, same items (gold labels minus original labels), paired stratified bootstrap
d="TMPR"; g=pd.read_parquet(f"out/splits/gold_{d}.parquet"); y,yo,w,st=g.label.values,g.orig_label.values,g.weight.values,g.stratum.values
P={m:[preds(m,d,s,True) for s in range(3)] for m in MAIN}; labels=["negative","positive"]; rng=np.random.default_rng(0); B=2000
by=[np.where(st==s)[0] for s in "AR"]; D={f"{a}-{b}":[] for a,b in itertools.combinations(MAIN,2)}; E={m:[] for m in MAIN}
for _ in range(B):
    ii=np.concatenate([rng.choice(v,len(v)) for v in by])
    sg={m:np.mean([wf1(y[ii],a[ii],w[ii],labels) for a in P[m]]) for m in MAIN}; so={m:np.mean([wf1(yo[ii],a[ii],w[ii],labels) for a in P[m]]) for m in MAIN}
    for m in MAIN: E[m].append(sg[m]-so[m])
    for k in D: a,b=k.split("-"); D[k].append((sg[a]-sg[b])-(so[a]-so[b]))
pt_g={m:np.mean([wf1(y,a,w,labels) for a in P[m]]) for m in MAIN}; pt_o={m:np.mean([wf1(yo,a,w,labels) for a in P[m]]) for m in MAIN}
out["TMPR_label_effect"]={"per_model":{m:[round(pt_g[m]-pt_o[m],4)]+[round(float(q),4) for q in np.percentile(E[m],[2.5,97.5])] for m in MAIN},
  "pair_diff_change":{k:[round((pt_g[k.split('-')[0]]-pt_g[k.split('-')[1]])-(pt_o[k.split('-')[0]]-pt_o[k.split('-')[1]]),4)]+[round(float(q),4) for q in np.percentile(v,[2.5,97.5])] for k,v in D.items()}}
# (c) rows removed because they share a normalized key with a gold text
from auditkit.loaders import LOADERS
from auditkit import core
fin=pd.read_csv("out/annotation_final.csv"); rm={}
for d in ["TMPR","TMRD","TRSAv1","winvoker"]:
    df=core.add_keys(LOADERS[d]()); keys=set(fin.loc[fin.dataset==d,"k_norm"]); k=df.k_norm.isin(keys)
    rm[d]={"rows_total":len(df),"unique_gold_texts":len(keys),"rows_removed":int(k.sum()),"extra_copies_removed":int(k.sum())-len(keys)}
    if d=="winvoker":
        c=pd.read_json  # placeholder
out["gold_removal"]=rm
json.dump(out,open("out/rev_extra.json","w"),indent=1); print(json.dumps(out,indent=1))
