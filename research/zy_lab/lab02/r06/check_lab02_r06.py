"""Closeout supplements: R01 source sensitivity and R04/R05 extreme-value replay.
Usage: python check_lab02_r06.py ARCHIVE PRIVATE_ROOT NEW_CSV [NEW_CSV ...]
Run R01-R05 independent checkers as well. No row-level output.
"""
import sys, csv, runpy
from pathlib import Path
from collections import Counter
from decimal import Decimal as D
archive, private, *files = sys.argv[1:]
private = Path(private)
root = Path(__file__).resolve().parent.parent
sys.argv = ['check', archive, str(private/'lab02_r01')]
z = runpy.run_path(str(root/'r01'/'check_lab02_r01.py'))
x, a, label, diff, expected = (z[k] for k in ('x','a','label','diff','expected'))
grp = x.groupby(['day','code','direction'])
collapsed = x.drop_duplicates(['day','code','direction','y','update']).groupby(['day','code','direction']).y.median()
ct = Counter()
for r in a[a.gap.le(3)].itertuples(index=False):
    k=r.direction; st=label(r.delta); p=(r.prev_day,r.code,k); q=(r.day,r.code,k)
    ct[k,'signature_collapse','n']+=1
    ct[k,'signature_collapse','different']+=st!=label(diff(collapsed[q],collapsed[p]))
    shared=r.brokers&r.prev_brokers
    if shared:
        v=grp.get_group(q); w=grp.get_group(p)
        d=diff(v[v.broker.isin(shared)].y.median(),w[w.broker.isin(shared)].y.median())
        ct[k,'shared_broker_restrict','n']+=1
        ct[k,'shared_broker_restrict','different']+=st!=label(d)
for k,v in ct.items():assert expected['sensitivity']['|'.join(k)]==v
print('PASS R01 supplementary sensitivity',dict(ct))
sys.path.insert(0,str(root/'r05'))
import run_lab02_r05 as r
old,days,_=r.load(archive);new,audit,_,_=r.read_new(files);nd=[a[0] for a in audit]
assert len(nd)==5 and len(set(nd))==5 and not set(nd)&set(days)
assert [a[2] for a in audit]==['3476ddc5c868ba3069dc7b2be3de1a95c2a852fca04988a2f680540d381f62bf','704d7266826bb8f6d8880a1bd3e0609b994f848940d35d23c4e8916cf28b3436','56ef4db4e4da847a192d2e9162183506b6cd5985925013895636ec1a8e8a2277','d4f296b39fd1645ec5bfe765a7df68045268063f11786ff32d7d89398aef2fe0','0ce242c6c2f0af24dab4b49f3c8a1aa54d16d28948ea01b0493606879b6ee66f']
combined={**old,**new};meta=r.metadata(archive,files,combined);od=r.core(days);nday=r.core(days+nd);oldentry=r.study(old,od,'old')
def replay(new):
    comb={**old,**new};en=oldentry+r.study(comb,nday,'new');ev=r.evaluate(comb,en,meta)
    oe=[e for e in ev if e['cohort']=='old'];ne=[e for e in ev if e['cohort']=='new']
    return ev,r.follow(old,od,oe)+r.follow(comb,nday,ne),r.follow(comb,nday,[e for e in oe if od.index(e['end'])>=len(od)-3])
filtered={k:[v for v in rows if v[1]<=10] for k,rows in new.items()};filtered={k:v for k,v in filtered.items() if v}
assert sum(map(len,new.values()))-sum(map(len,filtered.values()))==1
a=replay(new);b=replay(filtered);assert tuple(map(len,a))==(235,235,10) and a==b
print('PASS R04/R05 diagnostic extreme-value removal: 235 responses, 235 follow-ups, 10 crossing windows unchanged')
def equal(v,w):
    if v==w:return True
    try:return D(v)==D(w)
    except (ArithmeticError,ValueError):return False
for name,rr in zip(['events_PRIVATE','follow_PRIVATE','crossing_PRIVATE'],a):
    with (private/'lab02_r05'/f'{name}.csv').open(encoding='utf8') as f:stored=list(csv.DictReader(f))
    key=lambda q:tuple(q[k] for k in ('cohort','code','direction','start','anchor','end' if name=='events_PRIVATE' else 'event'))
    serialize=lambda q:{k:'' if v is None else str(v) for k,v in q.items()}
    av={key(q):serialize(q) for q in rr};bv={key(q):q for q in stored}
    assert len(av)==len(rr)==len(bv)==len(stored) and av.keys()==bv.keys()
    assert all(av[k].keys()==bv[k].keys() and all(equal(v,bv[k][f]) for f,v in av[k].items()) for k in av)
    print('PASS frozen semantic equality',name,len(rr))
