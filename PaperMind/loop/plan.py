"""Oracle produces limited error flags for a simulated feedback experiment.
The selector sees ONLY three severity levels per type, no coordinates or labels.
"""
from loop.common import *
import random,math,numpy as np
from scripts.score_math import match,CLASSES
def oracle(k):
    check_train(k)
    w,h,b=raw(k)
    t=np.array([[*e['bbox'],list(CLASSES).index(e['element_type'])] for e in annotations(k)],float)
    t[:,:4]*=np.array([w,h,w,h])/1000
    m=match(b,t)
    def level(n,d): return 0 if not n else (2 if n/max(d,1)>=.4 else 1)
    return [level(sum(t[j,4]==c and j not in m.values() for j in range(len(t))),sum(t[:,4]==c)) for c in range(3)]+[level(len(b)-len(m),len(b))]
def select(pool,flags):
    ordered=pool.copy()
    random.Random(202612).shuffle(ordered)
    # Balanced quotas across three omission categories plus false positives.
    ranked=ordered.copy()
    chosen=[]
    for j in range(120):
        c=[0,1,2,3][j%4]
        y=max(ranked,key=lambda k:(flags[k][c],sum(flags[k]),-max(flags[k])))
        ranked.remove(y);chosen.append(y)
    return {'R':ordered[:120],'F':chosen}
if __name__=='__main__':
    cold=keys('cold')
    pool=[k for k in keys('full') if k not in cold]
    flags={k:oracle(k) for k in pool}
    arms=select(pool,flags)
    sets={'D0':cold}
    for a,ids in arms.items():
        for r in range(1,4):sets[a+str(r)]=cold+ids[:40*r]
    assert all(len(set(sets[t]))==30+40*int(t[1]) for t in sets)
    put(PLAN,dict(seed=202612,sets=sets,pool=pool,flags=flags,selection='synthetic ordinal error flags, Q/I/S/FP, round-robin targeting high severity and error diversity vs seeded random',cold_sha=[sha(LAYOUT),sha(HEAD)],split=sha(LOCK),train=dict(size=960,epochs=5,lr=.00025,batch=5,seed=137,ocr_steps=80,ocr_interval=40,head_only=True),gate='val AP50 >= previous - .005, single OCR >= previous - .01; AP or text gain >= .005; weight ratio <= 1.10; preheat and check latency. Holdout only after freeze',code=sha(Path(__file__))),True)
    print(len(pool),len(set(arms['R'])&set(arms['F'])),sha(PLAN))
