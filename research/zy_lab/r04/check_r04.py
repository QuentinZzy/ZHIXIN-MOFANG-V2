"""Independent Decimal verification of R04 endpoint transitions and repair paths."""
import csv,zipfile,io,re,sys,datetime as dt
from decimal import Decimal as D
from statistics import median
from collections import defaultdict
from pathlib import Path
archive,out=sys.argv[1:];out=Path(out)
panel=defaultdict(lambda:defaultdict(list));valid=0
with zipfile.ZipFile(archive) as z:
 for n in sorted(z.namelist()):
  m=re.search(r'/02_data/raw_snapshot/[^/]*?(\d{4}-\d{2}-\d{2})\.csv$',n)
  if not m:continue
  day=m[1]
  for row in csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig'))):
   try:
    y=D(row['成交价']);dur=D(row['估值修正久期（中债）']);c=row['债券代码'];term=row['剩余期限'];mat=row['到期日'][:10].replace('/','-')
    if not re.fullmatch(r'\d+(?:\.\d+)?[YD]',term) or not y.is_finite() or not dur.is_finite() or y<=0 or dur<=0 or not c or dt.datetime.strptime(mat,'%Y-%m-%d').date()<=dt.date.fromisoformat(day):continue
   except (ValueError,TypeError,ArithmeticError):continue
   panel[day][c].append(y);valid+=1
panel={d:{c:median(ys) for c,ys in z.items()} for d,z in panel.items()}
assert (valid,sum(map(len,panel.values())))==(42017,30964)
days=[d for d in sorted(panel) if '2026-10-08'<=d<='2026-12-04' and dt.date.fromisoformat(d).weekday()<5]
windows=[('W1','2026-11-02','2026-11-03','2026-11-06'),('W2','2026-11-16','2026-11-17','2026-11-20'),('W3','2026-11-27','2026-11-30','2026-12-04')]
def pair(s,t):return {c:(panel[t][c]-panel[s][c])*100 for c in panel[s].keys()&panel[t].keys()}
def read(n):return list(csv.DictReader(open(out/n,encoding='utf8')))
for ep,suf in [(D('.5'),''),(D('1'),'_eps1')]:
 def count(v):
  v=list(v);return [sum(a>ep for a in v),sum(abs(a)<=ep for a in v),sum(a< -ep for a in v)]
 def direction(p):
  u,f,d=count(p.values());n=len(p);return 1 if n>=20 and 3*u>=2*n else -1 if n>=20 and 3*d>=2*n else 0
 def chk(row,ks,vs):assert [int(row[k]) for k in ks]==vs,(row,ks,vs)
 transitions=read('transitions'+suf+'.csv');ti=0
 for s,m,t in zip(days,days[1:],days[2:]):
  p,q=pair(s,m),pair(m,t);di=direction(p)
  if not di:continue
  r=transitions[ti];ti+=1;assert [s,m,t]==[r['start'],r['mid'],r['end']]
  common=p.keys()&q.keys();aligned={c for c,v in p.items() if v*di>ep};seen=aligned&q.keys()
  chk(r,['prior_direction','next_direction','prior_n','next_n','prior_aligned','triple','triple_prior_aligned','triple_next_aligned','aligned_seen','aligned_missing','continue_n','flat_n','reverse_n'],[di,direction(q),len(p),len(q),len(aligned),len(common),sum(p[c]*di>ep for c in common),sum(q[c]*di>ep for c in common),len(seen),len(aligned)-len(seen),*count(q[c]*di for c in seen)])
 assert ti==len(transitions)
 groups=read('first_day_follow'+suf+'.csv');paths=read('paths_PRIVATE'+suf+'.csv');gi=pi=0
 for w,s,r,last in windows:
  p=pair(s,r);future=[t for t in days if r<t<=last]
  for label,co in [('down',[c for c,v in p.items() if v< -ep]),('flat',[c for c,v in p.items() if abs(v)<=ep]),('up',[c for c,v in p.items() if v>ep])]:
   obs=[[((panel[t][c]-panel[r][c])*100,(panel[t][c]-panel[s][c])*100) for t in future if c in panel[t]] for c in co];obs=[v for v in obs if v];end=[(panel[last][c]-panel[r][c])*100 for c in co if c in panel[last]]
   row=groups[gi];gi+=1;assert (w,label)==(row['window'],row['initial']);chk(row,['pool','seen','unknown','first_up','first_flat','first_down','any_worse','any_improve','back_to_anchor','above_anchor','end_seen','end_unknown','end_up','end_flat','end_down'],[len(co),len(obs),len(co)-len(obs),*count(v[0][0] for v in obs),sum(any(a>ep for a,b in v) for v in obs),sum(any(a< -ep for a,b in v) for v in obs),sum(any(b>=-ep for a,b in v) for v in obs),sum(any(b>ep for a,b in v) for v in obs),len(end),len(co)-len(end),*count(end)])
  lookup={v['code']:v for v in paths if v['window']==w}
  for c,y in panel[s].items():
   obs=[(t,(panel[t][c]-y)*100) for t in days if r<=t<=last and c in panel[t]];j=next((j for j,(_,v) in enumerate(obs) if v< -ep),None)
   if j is None:assert c not in lookup;continue
   pi+=1;row=lookup[c];first,v=obs[j];later=obs[j+1:];gaps=[v-min(x for _,x in obs[j:k]) for k,(_,v) in enumerate(obs[j+1:],j+1)]
   assert row['first_improved']==first and D(row['first_bp'])==v
   assert row['later_seen']==str(bool(later)) and int(row['later_n'])==len(later)
   for k,v in [('any_retrace',any(g>ep for g in gaps)),('back_to_anchor',any(v>=-ep for _,v in later)),('above_anchor',any(v>ep for _,v in later)),('end_seen',bool(later and later[-1][0]==last)),('right_censored',first==last)]:assert row[k]==str(v),(w,c,k)
   if later:assert D(row['max_retrace'])==max([D(0)]+gaps)
 assert gi==len(groups) and pi==len(paths)
 print('PASS',ep,'transitions',ti,'first-day groups',gi,'individual observed paths',pi)
