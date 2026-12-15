import sys; sys.path.insert(0,"src")
from lib import *; from methods import *
D=load()
def show(n,f):
    m,_=evaluate(D,oof(D,f)); print(f"{n:34s}"+" ".join(f"{a}={m[a]:.3f}" for a in("meaning","assoc","nick","MRR","H@1","H@10")),flush=True)
for k in("ppmi","ppmi+c.2"):
    for l in(1e3,3,1,.3,.1,.03): show(f"wordfit {k} lam{l}",wordfit(l,k))
for s in(2,4,8): show(f"wordfit ppmi lam.3 sharpen{s}",wordfit(.3,"ppmi",sharpen=s))
