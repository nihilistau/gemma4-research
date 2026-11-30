import json, sys, difflib, numpy as np
sys.path.insert(0, "local")
import a07c_report as R
from a07_run import PERSONA
tok = R.tok
pid = tok(PERSONA, add_special_tokens=False)["input_ids"]
def wordy(t):
    s = tok.decode([int(t)]).strip(); return len(s) >= 3 and s.replace("-", "").isalnum()
PSET = {t for t in set(pid) if wordy(t)}
nv, no, sv = [], [], []
for k in [k for k in R.ks if k not in R.amb]:
    a_, b_ = R.reply_tokens(k, "persona"), R.reply_tokens(k, "wrongf")
    dw = np.array(R.S[f"{k}:wrongf"]["b2"]["lp_all"]) - np.array(R.S[f"{k}:wrongf"]["b0"]["lp_all"])
    if len(dw) != len(b_): continue
    sh = np.zeros(len(b_), bool)
    for blk in difflib.SequenceMatcher(None, a_, b_, autojunk=False).get_matching_blocks(): sh[blk.b:blk.b + blk.size] = True
    inp = np.array([int(t) in PSET for t in b_])
    if (~sh & inp).any(): nv.append(dw[~sh & inp].mean())
    if (~sh & ~inp).any(): no.append(dw[~sh & ~inp].mean())
print("new tokens that are persona-file words:", R.ci(nv), "| new tokens, other:", R.ci(no))
