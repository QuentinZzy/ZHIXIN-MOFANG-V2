"""R04: exact-endpoint comparisons for observed same-direction events, not causal attribution."""
import csv, sys, datetime as dt, re, zipfile, io
from collections import defaultdict
from decimal import Decimal as D
from pathlib import Path
from statistics import median
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'r03'))
from run_lab02_r03 import load,read_new,study
EPS=D('.5')
def sign(v):return 'up' if v>EPS else 'down' if v< -EPS else 'flat'
def metadata(archive,files,panel):
    a=defaultdict(set)
    def ingest(day,rows):
        for r in rows:
            c=r['债券代码'];term=r['剩余期限']
            if (day,c) not in panel:continue
            try:
                y=D(r['成交价']);du=D(r['估值修正久期（中债）'])
                if not re.fullmatch(r'\d+(?:\.\d+)?[YD]',term) or not y.is_finite() or not du.is_finite() or y<=0 or du<=0 or dt.datetime.strptime(r['到期日'][:10].replace('/','-'),'%Y-%m-%d').date()<=dt.date.fromisoformat(day):continue
                t=D(term[:-1])/(D('365.25') if term.endswith('D') else 1)
            except (ValueError,TypeError,ArithmeticError):continue
            rating=r['主体评级'].strip();market=r['所属交易市场'].strip()
            if rating and market and rating not in ('--','None','nan') and market not in ('--','None','nan'):
                a[day,c].add((rating,market,'<=1' if t<=1 else '1-3' if t<=3 else '3-5' if t<=5 else '>5'))
    with zipfile.ZipFile(archive) as z:
        for n in z.namelist():
            m=re.search(r'/02_data/raw_snapshot/[^/]*?(\d{4}-\d{2}-\d{2})\.csv$',n)
            if m:ingest(m[1],csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig'))))
    for file in files:
        b=Path(file).read_bytes()
        try:s=b.decode('utf-8-sig')
        except UnicodeDecodeError:s=b.decode('gb18030')
        ingest(re.search(r'\d{4}-\d{2}-\d{2}',Path(file).name)[0],csv.DictReader(io.StringIO(s)))
    return {k:next(iter(v)) for k,v in a.items() if len(v)==1}
def evaluate(panel,events,meta):
    maps=defaultdict(dict);dirs=defaultdict(dict)
    for (d,c),rows in panel.items():
        maps[d][c]=median(y for _,y,_,_ in rows)
        for k in ('GVN','TKN'):
            ys=[y for a,y,_,_ in rows if a==k]
            if ys:dirs[d,k][c]=median(ys)
    result=[]
    def changes(tab,s,t,c):return {i:(tab[t][i]-tab[s][i])*100 for i in tab[s].keys()&tab[t].keys() if i!=c}
    for e in events:
        if e['state']=='unknown':continue
        c,k,s,m,t=[e[q] for q in ('code','direction','start','anchor','end')];v=e['next_bp']
        allv=changes(maps,m,t,c); n=len(allv);u=sum(x>EPS for x in allv.values());d=sum(x< -EPS for x in allv.values())
        md='up' if n>=20 and 3*u>=2*n else 'down' if n>=20 and 3*d>=2*n else 'other' if n>=20 else 'unknown'
        own=(maps[t][c]-maps[m][c])*100
        med=median(allv.values()) if n>=20 else None
        dirmap={day:dirs[day,k] for day in (m,t)};dv=changes(dirmap,m,t,c);dm=median(dv.values()) if len(dv)>=5 else None
        key=meta.get((m,c));pv=[x for i,x in dv.items() if key is not None and meta.get((m,i))==key];pm=median(pv) if len(pv)>=3 else None
        source=[[(y,b) for a,y,b,_ in panel[day,c] if a==k] for day in (s,m,t)];common=set.intersection(*[{b for _,b in z if b} for z in source]);rp=rn=None
        if common:
            a,b,h=[median(y for y,br in z if br in common) for z in source];rp=(b-a)*100;rn=(h-b)*100
        result.append(dict(**e,market_n=n,market_state=md,market_med=med,all_bp=own,all_extra=own-med if med is not None else None,dir_n=len(dv),dir_med=dm,dir_extra=v-dm if dm is not None else None,peer_n=len(pv),peer_med=pm,peer_extra=v-pm if pm is not None else None,restricted_prior=rp,restricted_next=rn))
    return result

def main():
    archive,out,*files=sys.argv[1:];out=Path(out).resolve();root=Path(__file__).resolve().parents[4]
    if out==root or root in out.parents:raise ValueError('private output outside repository required')
    old,days,_=load(archive);new,audit,_,_=read_new(files);nd=[a[0] for a in audit];assert len(nd)==5 and not set(nd)&set(days)
    assert [a[2] for a in audit]==['3476ddc5c868ba3069dc7b2be3de1a95c2a852fca04988a2f680540d381f62bf','704d7266826bb8f6d8880a1bd3e0609b994f848940d35d23c4e8916cf28b3436','56ef4db4e4da847a192d2e9162183506b6cd5985925013895636ec1a8e8a2277','d4f296b39fd1645ec5bfe765a7df68045268063f11786ff32d7d89398aef2fe0','0ce242c6c2f0af24dab4b49f3c8a1aa54d16d28948ea01b0493606879b6ee66f']
    combined={**old,**new};meta=metadata(archive,files,combined)
    def core(ds):return [d for d in sorted(ds) if d>='2026-10-08' and dt.date.fromisoformat(d).weekday()<5]
    ev=study(old,core(days),'old')+study(combined,core(days+nd),'new');assert len(ev)==1221
    rows=evaluate(combined,ev,meta);assert len(rows)==235
    out.mkdir(parents=True,exist_ok=True)
    with (out/'events_PRIVATE.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('PASS',len(ev),'entry events;',len(rows),'observed responses')
if __name__=='__main__':main()
