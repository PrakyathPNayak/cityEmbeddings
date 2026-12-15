"""Does the data the user listed add anything on top of the city name's existing vector? (test cities)"""
import json, gc
from lib import *; from methods import *; from ablate_util import bundle, diff
YOURS = ["c_age_65up", "c_age_0_14", "c_road_deaths", "c_migrant_pct", "c_ethnic_diversity", "c_rel_muslim", "c_rel_christian", "c_rel_hindu", "c_rel_buddhist", "c_rel_jewish", "c_rel_unaffiliated"]
out = {}
for sp, lam in (("w2v", 1.), ("glove", .3), ("numberbatch", .3)):
    D = load(sp, "nonick"); _, ref = bundle(D, oof(D, raw_name()), "test")
    mine = lambda D, tr: unit(wordfit(lam=lam, groups=USER_GROUPS)(D, tr) + .1 * verbalise(D, YOURS))
    m, p = bundle(D, oof(D, blend([mine, raw_name()], [1, .5])), "test"); out[sp] = {**m, "vs name": diff(p, ref)}; print(sp, round(m["meaning"], 3), [round(x, 3) for x in out[sp]["vs name"]], flush=True); del D; gc.collect()
json.dump(out, open("results/yours_plus_name.json", "w"), indent=1)
