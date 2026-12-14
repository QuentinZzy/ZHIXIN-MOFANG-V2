"""R04: reported geography, exact-endpoint regional contrasts, city concentration."""
import csv,sys,io,re,zipfile,datetime as dt
from collections import defaultdict,Counter
from decimal import Decimal as D
from pathlib import Path
from statistics import median
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'r03'))
from run_lab03_r03 import load,read_new,attrs,durations,study
EPS=D('.5'); NA={'','--','None','nan','N/A','NA','NULL','null'}

def geography(archive,files):
    g=defaultdict(lambda:defaultdict(set))
    def ingest(day,rows):
        for r in rows:
            c=r['债券代码'];term=r['剩余期限']
            try:
                y=D(r['成交价']);u=D(r['估值修正久期（中债）'])
                if not re.fullmatch(r'\d+(?:\.\d+)?[YD]',term) or not y.is_finite() or not u.is_finite() or y<=0 or u<=0 or not c or dt.datetime.strptime(r['到期日'][:10].replace('/','-'),'%Y-%m-%d').date()<=dt.date.fromisoformat(day):continue
            except (ValueError,TypeError,ArithmeticError):continue
            for k,col in [('province','省份'),('city','地市'),('district','区县'),('urban','是否城投')]:
                s=r[col].strip()
                if s not in NA:g[day,c][k].add(s)
    with zipfile.ZipFile(archive) as z:
        for n in z.namelist():
            m=re.search(r'/02_data/raw_snapshot/[^/]*?(\d{4}-\d{2}-\d{2})\.csv$',n)
            if m:ingest(m[1],csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig'))))
    for f in files:
        b=Path(f).read_bytes()
        try:s=b.decode('utf-8-sig')
        except UnicodeDecodeError:s=b.decode('gb18030')
        ingest(re.search(r'\d{4}-\d{2}-\d{2}',Path(f).name)[0],csv.DictReader(io.StringIO(s)))
    return g

def evaluate(pairs,geo):
    quality=Counter(); panel=defaultdict(list); result=[]; levels=[('all',()),('rating_market_db',('rating','market','db')),('active',('rating','market','db','active')),('urban',('rating','market','db','active','urban'))]
    for (day,c),v in geo.items():
        if day<'2026-10-08' or dt.date.fromisoformat(day).weekday()>=5:continue
        co='old' if day<='2026-12-04' else 'new'
        for k in ('province','city','district','urban'):quality[co,k,'known' if len(v[k])==1 else 'missing' if not v[k] else 'conflict']+=1
    for p in pairs:
        v=geo[p['start'],p['code']];r={**p,**{k:next(iter(v[k])) if len(v[k])==1 else 'UNKNOWN' for k in ('province','city','urban')}}
        panel[tuple(r[k] for k in ('window','stage','start','end'))].append(r)
    for key,rows in sorted(panel.items()):
        for level,fields in levels:
            strata=defaultdict(list)
            for r in rows:
                group=tuple(r[k] for k in fields)
                if 'UNKNOWN' not in group and r['province']!='UNKNOWN':strata[group].append(r)
            for group,rs in sorted(strata.items()):
                for province in sorted({r['province'] for r in rs}):
                    a=[r for r in rs if r['province']==province];b=[r for r in rs if r['province']!=province]
                    if len(a)<2 or len(b)<2:continue
                    city=Counter(r['city'] for r in a if r['city']!='UNKNOWN');top=min(city,key=lambda k:(-city[k],k)) if city else '';rem=[r for r in a if r['city'] not in (top,'UNKNOWN')]
                    def med(rs,k):return median(r[k] for r in rs) if rs else ''
                    result.append(dict(zip(('window','stage','start','end'),key),level=level,group='|'.join(group) or 'ALL',province=province,n=len(a),other_n=len(b),other_provinces=len({r['province'] for r in b}),dy=med(a,'dy'),other_dy=med(b,'dy'),loss=med(a,'loss'),other_loss=med(b,'loss'),city_known=sum(city.values()),city_count=len(city),top_city_n=city[top] if top else 0,remain_n=len(rem),remain_dy=med(rem,'dy'),remain_loss=med(rem,'loss'),anchor_y=med(a,'anchor_y'),other_anchor_y=med(b,'anchor_y'),dur=med(a,'dur'),other_dur=med(b,'dur')))
    return dict(quality=[dict(cohort=c,field=k,status=s,n=n) for (c,k,s),n in sorted(quality.items()) if n],contrasts=result)

def main():
    archive,out,*files=sys.argv[1:];out=Path(out).resolve();root=Path(__file__).resolve().parents[4]
    if out==root or root in out.parents:raise ValueError('private output outside repository required')
    old,days,_=load(archive);new,audit,_,_=read_new(files);nd=[a[0] for a in audit];assert len(nd)==5 and not set(nd)&set(days)
    assert [a[2] for a in audit]==['3476ddc5c868ba3069dc7b2be3de1a95c2a852fca04988a2f680540d381f62bf','704d7266826bb8f6d8880a1bd3e0609b994f848940d35d23c4e8916cf28b3436','56ef4db4e4da847a192d2e9162183506b6cd5985925013895636ec1a8e8a2277','d4f296b39fd1645ec5bfe765a7df68045268063f11786ff32d7d89398aef2fe0','0ce242c6c2f0af24dab4b49f3c8a1aa54d16d28948ea01b0493606879b6ee66f']
    panel={**old,**new};a=attrs(archive,files);du=durations(archive,files);assert len(panel)==34101 and sum(map(len,du.values()))==46276
    p=study(panel,days+nd,a,du)['pairs_PRIVATE'];assert len(p)==766
    g=geography(archive,files);r=evaluate(p,g);out.mkdir(parents=True,exist_ok=True)
    for name,rows in r.items():
        with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('PASS',[(k,len(v)) for k,v in r.items()])
if __name__=='__main__':main()
