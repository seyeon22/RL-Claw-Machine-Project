import sys,time,numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run import *
P={'random':dict(kind='rule',name='random'),'nearest':dict(kind='rule',name='nearest'),'highest':dict(kind='rule',name='highest'),'accessible':dict(kind='rule',name='accessible'),'heur':dict(kind='rule',name='heuristic'),
 'look1':dict(kind='lookahead',base=dict(kind='rule',name='heuristic'),depth=1,samples=3),'look4':dict(kind='lookahead',base=dict(kind='rule',name='heuristic'),depth=4,samples=3)}
if len(sys.argv)>1: P={k:v for k,v in P.items() if not k.startswith('look')}
jobs=[]
for w in (None,.11,.13,.15,.18,.26):
    lay=dict(pit=None) if w is None else dict(pit=(w,w),layers=1 if w==.26 else None)
    for n,p in P.items(): jobs.append((f'{w}|{n}',p,dict(level=lay),range(200,236)))
t=time.time(); d=evaluate(jobs,chunk=3); print(time.time()-t)
d[['w','pol']]=d.label.str.split('|',expand=True)
for c in ('ret','frac','miss','attempts'): print(c); print(d.pivot_table(index='w',columns='pol',values=c)[list(P)].round(2))
