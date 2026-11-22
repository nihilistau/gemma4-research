import numpy as np, json
W=np.load("wiki.npz"); C=np.load("code.npz")
E=128; L=30
out={}
for key in ["counts","mass"]:
    w=W[key]/W[key].sum(1,keepdims=True); c=C[key]/C[key].sum(1,keepdims=True)
    out[key]=(w,c)
w,c=out["mass"]
ent=lambda p:-(p*np.log(np.clip(p,1e-12,None))).sum(1)/np.log(E)
ntok_w=W["counts"].sum()/(L*8); ntok_c=C["counts"].sum()/(L*8)
print(f"tokens wiki={ntok_w:.0f} code={ntok_c:.0f}; gate mass per token-layer wiki={W['mass'].sum()/(ntok_w*L):.4f} code={C['mass'].sum()/(ntok_c*L):.4f}")
ew,ec=ent(w),ent(c)
# specialisation: JS divergence per layer
m=(w+c)/2; kl=lambda p,q:(p*np.log(np.clip(p,1e-12,None)/np.clip(q,1e-12,None))).sum(1)
js=(kl(w,m)+kl(c,m))/2/np.log(2)
print("layer  H_wiki H_code  JS(bits)")
for l in range(L): print(f"{l:5d}  {ew[l]:.3f}  {ec[l]:.3f}  {js[l]:.3f}" + ("  G" if l in (5,11,17,23,29) else ""))
thr=0.1/E
cold=(w<thr)&(c<thr)
print("cold experts (mass share < 0.1/128 on both):", int(cold.sum()), "of", L*E, "; per layer:", cold.sum(1).tolist())
cold5=(w<1/(E*4))&(c<1/(E*4))
print("experts < 0.25/128 on both:", int(cold5.sum()))
# specialists: share ratio
r=np.log2(np.clip(w,1e-9,None)/np.clip(c,1e-9,None))
big=(np.maximum(w,c)>2/E)
idx=np.argwhere(big&(np.abs(r)>2))
print("strong specialists (>2/128 share in one corpus, >4x ratio):", len(idx), " wiki-side:", int((r[big]>2).sum()), " code-side:", int((r[big]<-2).sum()))
# cumulative: experts needed per layer for 80% of mass
k80=lambda p:(np.cumsum(np.sort(p,1)[:,::-1],1)<0.8).sum(1)+1
print("experts for 80% mass  wiki:",k80(w).tolist()); print("                      code:",k80(c).tolist())
json.dump({"tokens":{"wiki":ntok_w,"code":ntok_c},"entropy_wiki":ew.round(4).tolist(),"entropy_code":ec.round(4).tolist(),"js_bits":js.round(4).tolist(),
 "cold_lt_0.1_over_128_both":int(cold.sum()),"cold_per_layer":cold.sum(1).tolist(),"k80_wiki":k80(w).tolist(),"k80_code":k80(c).tolist(),
 "specialists":[{"layer":int(l),"expert":int(e),"wiki":float(w[l,e]),"code":float(c[l,e])} for l,e in idx]},open("combined.json","w"),indent=1)
