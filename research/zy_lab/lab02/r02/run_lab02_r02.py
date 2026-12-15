"""LAB02-R02: concurrent observed direction responses; all case outputs PRIVATE."""
import argparse, csv, io, re, sys, zipfile, datetime as dt
from collections import Counter, defaultdict
from decimal import Decimal as D
from statistics import median
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'r01'))
from run_lab02_r01 import load, label, bp, EPS

def metadata(archive):
    result=defaultdict(lambda:defaultdict(set))
    with zipfile.ZipFile(archive) as z:
        for n in z.namelist():
            m=re.search(r'/02_data/raw_snapshot/[^/]*?(\d{4}-\d{2}-\d{2})\.csv$',n)
            if not m: continue
            day=m[1]
            for r in csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig'))):
                try:
                    y=D(r['成交价']);dur=D(r['估值修正久期（中债）']);term=r['剩余期限'];c=r['债券代码']
                    if not re.fullmatch(r'\d+(?:\.\d+)?[YD]',term) or not y.is_finite() or not dur.is_finite() or y<=0 or dur<=0 or not c or dt.datetime.strptime(r['到期日'][:10].replace('/','-'),'%Y-%m-%d').date()<=dt.date.fromisoformat(day):continue
                    t=D(term[:-1])/(D('365.25') if term.endswith('D') else 1)
                except (ValueError,TypeError,ArithmeticError):continue
                for k,v in [('rating',r['主体评级']),('province',r['省份']),('kind',r['债券类型']),('tenor','<=1' if t<=1 else '1-3' if t<=3 else '3-5' if t<=5 else '>5')]:
                    if v.strip() and v not in ('nan','None','--'):result[day,c][k].add(v.strip())
    return {key:{k:next(iter(s)) if len(s)==1 else 'UNKNOWN' for k,s in val.items()} for key,val in result.items()}

def study(panel,days,meta):
    core=[d for d in days if '2026-10-08'<=d<='2026-12-04' and dt.date.fromisoformat(d).weekday()<5];ix={d:i for i,d in enumerate(core)}
    series=defaultdict(list); daily=Counter(); cases=[];groups=Counter();sources=Counter();episodes=Counter(); market={}; allmed=defaultdict(dict)
    for (d,c),rows in sorted(panel.items()):
        if d not in ix:continue
        allmed[d][c]=median(y for _,y,_,_ in rows)
        for k in ('GVN','TKN'):
            r=[(y,b) for a,y,b,_ in rows if a==k]
            if r:series[c,k].append((d,median(y for y,_ in r),len(r),{b for _,b in r if b}))
    for s,t in zip(core,core[1:]):
        v=[bp(allmed[t][c],allmed[s][c]) for c in allmed[s].keys()&allmed[t].keys()];n=len(v);u=sum(a>EPS for a in v);d=sum(a< -EPS for a in v)
        market[t]=(n,u,n-u-d,d,'up' if n>=20 and 3*u>=2*n else 'down' if n>=20 and 3*d>=2*n else 'other')
    for (c,k),obs in series.items():
        for j in range(1,len(obs)):
            a,b=obs[j-1:j+1];s,m=a[0],b[0];prior=bp(b[1],a[1])
            if ix[m]-ix[s]>3 or prior<=EPS:continue
            future=core[ix[m]+1:ix[m]+4];nxt=obs[j+1] if j+1<len(obs) else None
            seen=nxt is not None and nxt[0] in future
            episodes[k,'total']+=1;episodes[k,'seen' if seen else 'no_seen']+=1
            if len(future)<3:episodes[k,'truncated_calendar']+=1
            if not seen and len(future)<3:episodes[k,'unseen_truncated']+=1
            for t in future:
                if seen and t>nxt[0]:break
                daily[t,k,'eligible']+=1
                if not seen or t!=nxt[0]:continue
                now=bp(nxt[1],b[1]);st='stops' if now<=EPS else 'continues';daily[t,k,'seen']+=1;daily[t,k,st]+=1
                common=a[3]&b[3]&nxt[3];multi=not(a[2]==b[2]==nxt[2]==1)
                if common:daily[t,k,st+'_common']+=1
                if common and multi:daily[t,k,st+'_stronger']+=1
                attr=meta.get((m,c),{});case=dict(code=c,direction=k,start=s,mid=m,end=t,prior_bp=str(prior),current_bp=str(now),state=st,common_broker=bool(common),multi=multi,**{q:attr.get(q,'UNKNOWN') for q in ('rating','tenor','province','kind')})
                cases.append(case)
                for dim in ('rating','tenor','province','kind'):groups[t,k,st,dim,case[dim]]+=1
                for broker in nxt[3]:sources[t,k,st,broker]+=1
    dr=[]
    for t in core[1:]:
        n,u,f,d,md=market[t]
        for k in ('GVN','TKN'):
            r={q:daily[t,k,q] for q in ('eligible','seen','stops','continues','stops_common','stops_stronger','continues_common','continues_stronger')};assert r['seen']==r['stops']+r['continues']
            g=[v for v in cases if v['end']==t and v['direction']==k and v['state']=='stops'];top=max((v for (day,di,st,br),v in sources.items() if (day,di,st)==(t,k,'stops')),default=0)
            dr.append(dict(date=t,direction=k,**r,unseen_today=r['eligible']-r['seen'],market_n=n,market_up=u,market_flat=f,market_down=d,market_direction=md,stop_ratings=len({v['rating'] for v in g}-{'UNKNOWN'}),stop_tenors=len({v['tenor'] for v in g}-{'UNKNOWN'}),stop_provinces=len({v['province'] for v in g}-{'UNKNOWN'}),stop_kinds=len({v['kind'] for v in g}-{'UNKNOWN'}),top_broker_event_count=top))
    er=[dict(direction=k,**{q:episodes[k,q] for q in ('total','seen','no_seen','truncated_calendar','unseen_truncated')}) for k in ('GVN','TKN')]
    gr=[dict(date=t,direction=k,state=st,dimension=dim,group=g,n=v) for (t,k,st,dim,g),v in sorted(groups.items())]
    return dr,er,gr,cases

def main():
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('out');args=p.parse_args();out=Path(args.out).resolve();root=Path(__file__).resolve().parents[4]
    if out==root or root in out.parents:p.error('private output must be outside repository')
    out.mkdir(parents=True,exist_ok=True);panel,days,_=load(args.archive)
    for name,rows in zip(('daily','episodes','groups_PRIVATE','cases_PRIVATE'),study(panel,days,metadata(args.archive))):
        with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('PASS: wrote private outputs')
if __name__=='__main__':main()
