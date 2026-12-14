"""Independent closeout check: nine fixed endpoints and R03 group/remainder counts.
Reads only the private archive and prior private CSV summaries; prints aggregates.
Usage: python check_r06.py ARCHIVE R02_WINDOW_CSV R03_GROUPS_CSV
"""
import csv, datetime as dt, hashlib, io, re, sys, zipfile
from collections import Counter, defaultdict
from decimal import Decimal as D
from statistics import median

archive, window_csv, groups_csv = sys.argv[1:]
EPS=D('0.5')
DIMS=['rating','tenor','province','kind','active']
NA={'', '#N/A', '#N/A N/A', '#NA', '-1.#IND', '-1.#QNAN', '-NaN', '-nan', '1.#IND', '1.#QNAN', '<NA>', 'N/A', 'NA', 'NULL', 'NaN', 'None', 'n/a', 'nan', 'null'}
rows=defaultdict(lambda:defaultdict(list)); raw=valid=0; days=[]
with zipfile.ZipFile(archive) as z:
    mn=next(n for n in z.namelist() if n.endswith('/05_archive/MANIFEST_SHA256.csv'))
    manifest={r['relative_path']:r['sha256'] for r in csv.DictReader(io.StringIO(z.read(mn).decode('utf-8-sig')))}
    for n in sorted(z.namelist()):
        m=re.search(r'/02_data/raw_snapshot/[^/]*?(\d{4}-\d{2}-\d{2})\.csv$',n)
        if not m: continue
        day=m[1]; days.append(day); b=z.read(n)
        assert hashlib.sha256(b).hexdigest()==manifest['02_data/'+n.split('/02_data/',1)[1]]
        for r in csv.DictReader(io.StringIO(b.decode('utf-8-sig'))):
            raw+=1
            try:
                y=D(r['成交价']); dur=D(r['估值修正久期（中债）']); term=r['剩余期限']; c=r['债券代码']
                if not re.fullmatch(r'\d+(?:\.\d+)?[YD]',term) or not y.is_finite() or not dur.is_finite() or y<=0 or dur<=0 or c in NA or dt.datetime.strptime(r['到期日'][:10].replace('/','-'),'%Y-%m-%d').date()<=dt.date.fromisoformat(day): continue
            except (ValueError,TypeError,ArithmeticError): continue
            t=D(term[:-1])/(D('365.25') if term.endswith('D') else 1)
            tenor='<=1' if t<=1 else '1-3' if t<=3 else '3-5' if t<=5 else '>5'
            rows[day][c].append((y,r['主体评级'],tenor,r['省份'],r['债券类型'])); valid+=1
assert (len(set(days)),raw,valid,sum(map(len,rows.values())))==(63,56134,42017,30964)
def stable(v):
    s=set(v)-NA
    return next(iter(s)) if len(s)==1 else 'UNKNOWN'
days=[d for d in sorted(days) if dt.date.fromisoformat(d).weekday()<5]
panel={}
for i,d in enumerate(days):
    history=Counter(c for t in days[max(0,i-20):i] for c in rows[t])
    panel[d]={}
    for c,v in rows[d].items():
        n=history[c]; active='0' if n==0 else '1' if n==1 else '2-3' if n<=3 else '>=4'
        panel[d][c]=(median(x[0] for x in v),*[stable(x[k] for x in v) for k in range(1,5)],active)
def pair(s,t):return {c:(panel[t][c][0]-panel[s][c][0])*100 for c in panel[s].keys()&panel[t].keys()}
def counts(vals):
    v=list(vals);return len(v),sum(x>EPS for x in v),sum(abs(x)<=EPS for x in v),sum(x< -EPS for x in v)
def direction(n,u,f,d,minimum):return 1 if n>=minimum and 3*u>=2*n else -1 if n>=minimum and 3*d>=2*n else 0
ncheck=0
with open(window_csv,encoding='utf8') as f:
    for r in csv.DictReader(f):
        s,t=r['start'],r['end']; p=pair(s,t); n,u,flat,d=counts(p.values())
        assert [len(panel[s]),n,u,flat,d]==[int(r[k]) for k in ['pool','matched','up','flat','down']]
        assert median(p.values())==D(r['median_bp']); ncheck+=1
assert ncheck==9
print('PASS fixed-window endpoints:',ncheck)
core=[d for d in days if '2026-10-08'<=d<='2026-12-04']; checks=0; expected={}; summary=Counter()
for s,t in zip(core,core[1:]):
    p=pair(s,t); market=direction(*counts(p.values()),20)
    for j,dim in enumerate(DIMS,1):
        groups=defaultdict(set)
        for c,v in panel[s].items():groups[v[j]].add(c)
        for k,ids in groups.items():
            n,u,f,d=counts(p[c] for c in p.keys()&ids); rest=direction(*counts(p[c] for c in p.keys()-ids),20); gd=direction(n,u,f,d,5); known=k not in ('UNKNOWN','nan','')
            expected[s,t,dim,k]=(len(ids),n,u,f,d,market,rest,gd,known)
            if known and n>=5 and rest:
                summary[dim,'eligible']+=1; summary[dim,'same']+=gd==rest;summary[dim,'opposite']+=gd==-rest
with open(groups_csv,encoding='utf8') as f:
    for r in csv.DictReader(f):
        k=tuple(r[x] for x in ['start','end','dim','group']); expected_row=expected.pop(k)
        actual=tuple(int(r[x]) for x in ['pool','matched','up','flat','down','market_direction','rest_direction','group_direction'])+(r['known']=='True',)
        assert actual==expected_row,(k,actual,expected_row);checks+=1
assert not expected
print('PASS R03 group rows:',checks)
for dim in DIMS:print(dim,summary[dim,'same'],summary[dim,'eligible'],summary[dim,'opposite'])
