"""Independent stdlib/Decimal check of all GVN events and previous-step counts."""
import csv, zipfile, io, re, sys, datetime as dt, hashlib
from decimal import Decimal as D
from statistics import median
from collections import defaultdict, Counter
from pathlib import Path
archive,out=sys.argv[1:];out=Path(out);q=D('.5')
panel=defaultdict(lambda:defaultdict(lambda:defaultdict(list)));valid=0
with zipfile.ZipFile(archive) as z:
    mn=next(n for n in z.namelist() if n.endswith('/05_archive/MANIFEST_SHA256.csv'))
    manifest={r['relative_path']:r['sha256'] for r in csv.DictReader(io.StringIO(z.read(mn).decode('utf-8-sig')))}
    days=[];raw=0
    for n in sorted(z.namelist()):
        m=re.search(r'/02_data/raw_snapshot/[^/]*?(\d{4}-\d{2}-\d{2})\.csv$',n)
        if not m:continue
        day=m[1];days.append(day);b=z.read(n);assert hashlib.sha256(b).hexdigest()==manifest['02_data/'+n.split('/02_data/',1)[1]]
        for row in csv.DictReader(io.StringIO(b.decode('utf-8-sig'))):
            raw+=1
            try:
                y=D(row['成交价']);dur=D(row['估值修正久期（中债）']);c=row['债券代码'];term=row['剩余期限'];mat=row['到期日'][:10].replace('/','-')
                if not re.fullmatch(r'\d+(?:\.\d+)?[YD]',term) or not y.is_finite() or not dur.is_finite() or y<=0 or dur<=0 or not c or dt.datetime.strptime(mat,'%Y-%m-%d').date()<=dt.date.fromisoformat(day):continue
            except (ValueError,TypeError,ArithmeticError):continue
            panel[c][day]['all'].append(y);valid+=1
            if row['方向']=='GVN':panel[c][day]['gvn'].append(y)
assert (len(days),raw,valid,len(panel),sum(map(len,panel.values())))==(63,56134,42017,12385,30964)
days=[d for d in sorted(days) if '2026-10-08'<=d<='2026-12-04' and dt.date.fromisoformat(d).weekday()<5];ix={d:i for i,d in enumerate(days)}
def bp(a,b):return (a-b)*100
def sign(v):return 'up' if v>q else 'down' if v< -q else 'flat'
def rows(n):return list(csv.DictReader(open(out/(n+'_PRIVATE.csv'),encoding='utf8')))
found={}
for c,p in panel.items():
    observed=[d for d in days if d in p and p[d]['gvn']]
    for a,b,t in zip(observed,observed[1:],observed[2:]):
        if ix[b]-ix[a]>3 or ix[t]-ix[b]>3:continue
        prior=bp(median(p[b]['gvn']),median(p[a]['gvn']));now=bp(median(p[t]['gvn']),median(p[b]['gvn']))
        if prior<=q:continue
        f=days[ix[t]+1:ix[t]+4];nxt=next((d for d in f if d in p),None);current=bp(median(p[t]['all']),median(p[b]['all']));future=bp(median(p[nxt]['all']),median(p[t]['all'])) if nxt else None
        found[(c,a,b,t)]=(prior,now,bp(median(p[b]['all']),median(p[a]['all'])),current,'stabilizes' if now<=q else 'continues_up',nxt or '',future,len(f),'/'.join(str(len(p[d]['gvn'])) for d in (a,b,t)))
r=rows('gvn');assert len(r)==len(found)==91
for row in r:
    v=found.pop(tuple(row[k] for k in ('code','start','mid','event')))
    assert tuple(D(row[k]) for k in ('prior_gvn_bp','current_gvn_bp','prior_all_bp','current_all_bp'))==v[:4]
    assert (row['classification'],row['next_day'],int(row['available_days']),row['gvn_counts'])==(v[4],v[5],v[7],v[8])
    assert row['outcome']==(sign(v[6]) if v[6] is not None else 'unknown')
    if v[6] is not None:assert D(row['next_all_bp'])==v[6]
windows=[('W1','2026-11-02','2026-11-03','2026-11-06'),('W2','2026-11-16','2026-11-17','2026-11-20'),('W3','2026-11-27','2026-11-30','2026-12-04')]
f={};t={}
for w,s,repair,last in windows:
    for c,p in panel.items():
        if s not in p:continue
        y=median(p[s]['all']);obs=[(d,bp(median(p[d]['all']),y)) for d in days if repair<=d<=last and d in p]
        if obs and obs[0][0]==repair:
            _,v=obs[0];n=obs[1] if len(obs)>1 else None;f[w,c]=(v,n)
        j=next((i for i,(_,v) in enumerate(obs) if v< -q),None)
        if j is None:continue
        bestday,best=obs[j]
        for k,(d,v) in enumerate(obs[j+1:],j+1):
            if v-best>q:
                t[w,c]=(obs[j],bestday,best,d,v,v-best,obs[k+1] if k+1<len(obs) else None);break
            if v<best:bestday,best=d,v
rr=rows('first');assert len(rr)==len(f)==218
for row in rr:
    peers=[v for (w,c),(v,n) in f.items() if w==row['window'] and c!=row['code']]
    n=len(peers);md='up' if n>=20 and 3*sum(v>q for v in peers)>=2*n else 'down' if n>=20 and 3*sum(v< -q for v in peers)>=2*n else 'other'
    assert row['market_other']==md
    v,n=f[row['window'],row['code']];assert D(row['initial_bp'])==v and row['initial']==sign(v)
    assert row['next_day']==(n[0] if n else '') and row['outcome']==(sign(n[1]-v) if n else 'unknown')
    if n:assert D(row['next_vs_event'])==n[1]-v and D(row['next_vs_anchor'])==n[1]
rr=rows('retrace');assert len(rr)==len(t)==16
for row in rr:
    i,bd,b,d,v,g,n=t[row['window'],row['code']]
    assert (row['first'],D(row['first_bp']))==i
    assert (row['best_day'],D(row['best_bp']),row['event'],D(row['event_bp']),D(row['retrace_bp']))==(bd,b,d,v,g)
    assert row['next_day']==(n[0] if n else '') and row['outcome']==(sign(n[1]-v) if n else 'unknown')
    if n:assert D(row['next_bp'])==n[1]
print('PASS: 63 hashes; 91 directional events, 218 first-day observations, 16 first retracements; independent keys, values, and market_other labels verified.')
