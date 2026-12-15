"""Independent standard-library check of R02/R03 endpoints and first-observed counts."""
import csv,zipfile,io,re,sys,datetime as dt
from decimal import Decimal as D
from statistics import median
from collections import defaultdict,Counter
from pathlib import Path
archive,out=sys.argv[1:];out=Path(out);q=D('0.5')
panel=defaultdict(lambda:defaultdict(list));dates=[];valid=0
with zipfile.ZipFile(archive) as z:
 for n in sorted(z.namelist()):
  m=re.search(r'/02_data/raw_snapshot/[^/]*?(\d{4}-\d{2}-\d{2})\.csv$',n)
  if not m:continue
  day=m[1];dates.append(day)
  for row in csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig'))):
   try:
    y=D(row['成交价']);dur=D(row['估值修正久期（中债）']);c=row['债券代码'];term=row['剩余期限'];mat=row['到期日'][:10].replace('/','-')
    if not re.fullmatch(r'\d+(?:\.\d+)?[YD]',term) or not y.is_finite() or not dur.is_finite() or y<=0 or dur<=0 or not c or dt.datetime.strptime(mat,'%Y-%m-%d').date()<=dt.date.fromisoformat(day):continue
   except (ValueError,TypeError,ArithmeticError):continue
   panel[day][c].append(y);valid+=1
panel={d:{c:median(ys) for c,ys in z.items()} for d,z in panel.items()}
assert (valid,sum(map(len,panel.values())))==(42017,30964)
def pair(s,t):return {c:(panel[t][c]-panel[s][c])*100 for c in panel[s].keys()&panel[t].keys()}
def count(p,e):return (sum(v>e for v in p.values()),sum(abs(v)<=e for v in p.values()),sum(v< -e for v in p.values()))
def rows(n):return list(csv.DictReader(open(out/n,encoding='utf8')))
def verify_daily(name,e,special=False):
 days=[d for d in sorted(dates) if d>='2026-10-08' and (special or dt.date.fromisoformat(d).weekday()<5)]
 stats=Counter();a=rows(name) if name else None
 for i,(s,t) in enumerate(zip(days,days[1:])):
  p=pair(s,t);u,f,d=count(p,e);n=len(p);di=1 if n>=20 and 3*u>=2*n else -1 if n>=20 and 3*d>=2*n else 0;stats[di]+=1
  if a:
   r=a[i];assert (s,t,n,u,f,d,di)==(r['start'],r['end'],int(r['matched']),int(r['up']),int(r['flat']),int(r['down']),int(r['direction']))
 return stats
for name,e in [('daily.csv',q),('eps0.csv',D(0)),('eps1.csv',D(1))]:print(name,verify_daily(name,e))
print('special days',verify_daily(None,q,True))
obs=rows('first.csv');checks=0
for key in sorted({(r['window'],r['phase']) for r in obs}):
 prior=set();ever=set();desired=1 if key[1]=='pressure' else -1
 for r in [r for r in obs if (r['window'],r['phase'])==key]:
  p=pair(r['anchor'],r['date']);ids=set(p);moves={c for c,v in p.items() if desired*v>q};ns=ids-prior;nm=moves-ever;opposite={c for c,v in p.items() if desired*v< -q}
  got=[len(ids),len(ns),len(prior|ids),len(moves),len(nm),len(moves&ns),len(nm&prior),len(moves&ever),len(opposite),len(opposite&ever),len(ever|moves)]
  assert got==[int(r[k]) for k in ['seen','first_seen','ever_seen','moving','first_move','new_seen_move','repeat_seen_first_move','repeated_move','opposite','opposite_after_move','ever_move']]
  prior|=ids;ever|=moves;checks+=1
print('fixed-anchor rows independently checked',checks)
for w,s,t in [('W1','2026-11-02','2026-11-06'),('W2','2026-11-16','2026-11-20'),('W3','2026-11-27','2026-12-04')]:
 p=pair(s,t);print('R02 correction',w,[(str(e),count(p,e)) for e in [D(0),q,D(1)]])
