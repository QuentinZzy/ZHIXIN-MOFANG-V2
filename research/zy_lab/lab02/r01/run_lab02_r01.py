"""LAB02-R01: observed direction/price paths, not trade size or aggressor inference."""
import argparse, csv, datetime as dt, hashlib, io, json, re, zipfile
from collections import Counter, defaultdict
from decimal import Decimal as D
from pathlib import Path
from statistics import median

EPS=D('0.5')
DIRS=('GVN','TKN','TRD')
def label(v): return 'up' if v>EPS else 'down' if v< -EPS else 'flat'
def bp(a,b): return (a-b)*100

def load(archive):
    raw=valid=0; days=[]; panel=defaultdict(list); dup=Counter()
    with zipfile.ZipFile(archive) as z:
        mn=next(n for n in z.namelist() if n.endswith('/05_archive/MANIFEST_SHA256.csv'))
        manifest={r['relative_path']:r['sha256'] for r in csv.DictReader(io.StringIO(z.read(mn).decode('utf-8-sig')))}
        for n in sorted(z.namelist()):
            m=re.search(r'/02_data/raw_snapshot/[^/]*?(\d{4}-\d{2}-\d{2})\.csv$',n)
            if not m: continue
            d=m[1]; days.append(d); b=z.read(n)
            assert hashlib.sha256(b).hexdigest()==manifest['02_data/'+n.split('/02_data/',1)[1]]
            for r in csv.DictReader(io.StringIO(b.decode('utf-8-sig'))):
                raw+=1; dup[(d,tuple(list(r.values())[:22]))]+=1
                try:
                    y=D(r['成交价']); dur=D(r['估值修正久期（中债）']); c=r['债券代码']; term=r['剩余期限']
                    if not re.fullmatch(r'\d+(?:\.\d+)?[YD]',term) or not y.is_finite() or not dur.is_finite() or y<=0 or dur<=0 or not c or dt.datetime.strptime(r['到期日'][:10].replace('/','-'),'%Y-%m-%d').date()<=dt.date.fromisoformat(d): continue
                except (ValueError,TypeError,ArithmeticError): continue
                panel[d,c].append((r['方向'],y,r['经纪商'].strip(),r['更新时间'].strip())); valid+=1
    assert (len(set(days)),raw,valid,len(panel),len({c for d,c in panel}))==(63,56134,42017,30964,12385)
    return panel,sorted(days),sum(v-1 for v in dup.values())

def study(panel,days,exact_duplicates):
    core=[d for d in days if '2026-10-08'<=d<='2026-12-04' and dt.date.fromisoformat(d).weekday()<5]; ix={d:i for i,d in enumerate(core)}
    counts=Counter(); pairs=Counter(); triples=Counter(); mixed=Counter(); sensitivity=Counter(); cases=[]; series=defaultdict(list)
    counts['exact_duplicate_all_raw']=exact_duplicates; counts['core_days']=len(core)
    for (d,c),rows in sorted(panel.items()):
        if d not in ix: continue
        counts['bond_days']+=1; counts['records']+=len(rows); counts['missing_broker']+=sum(not b for _,_,b,_ in rows); counts['missing_update']+=sum(not t for _,_,_,t in rows)
        counts['time_shape_ok']+=sum(bool(re.fullmatch(r'(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d',t)) for _,_,_,t in rows)
        signature=defaultdict(list)
        for k,y,b,t in rows: signature[k,y,t].append(b)
        for (k,y,t),bs in signature.items():
            if t and len(set(b for b in bs if b))>1: counts['cross_broker_same_time_y_groups']+=1; counts['cross_broker_same_time_y_records']+=len(bs)
        all_y=median([y for _,y,_,_ in rows]); by={k:[(y,b,t) for a,y,b,t in rows if a==k] for k in DIRS}; counts['direction_patterns:'+','.join(k for k in DIRS if by[k])]+=1
        for k in DIRS:
            v=by[k]
            if not v: continue
            counts[k+':records']+=len(v); counts[k+':bond_days']+=1; counts[k+':single_record']+=len(v)==1; counts[k+':multi_broker']+=len({b for _,b,_ in v if b})>1
            series[c,k].append((d,v,all_y))
        if by['GVN'] and by['TKN']:
            g=[y for y,_,_ in by['GVN']]; t=[y for y,_,_ in by['TKN']]; gap=bp(median(g),median(t)); mixed['n']+=1; mixed[label(gap)]+=1; mixed['disjoint_ranges']+=max(g)<min(t) or max(t)<min(g); mixed['one_each']+=len(g)==len(t)==1
    def med(v):return median(y for y,_,_ in v)
    def unique(v):return median(y for y,t in {(y,t) for y,_,t in v})
    for (c,k),obs in series.items():
        for (s,a,ay),(t,b,by) in zip(obs,obs[1:]):
            gap=ix[t]-ix[s]; change=bp(med(b),med(a)); both={v for _,v,_ in a if v}&{v for _,v,_ in b if v}; single=len(a)==len(b)==1
            pairs[k,'all','n']+=1; pairs[k,'all',label(change)]+=1
            if gap>3:continue
            for group in ['short','gap'+str(gap),'single_both' if single else 'multi_at_least_one','shared_broker' if both else 'no_shared_broker']:
                pairs[k,group,'n']+=1; pairs[k,group,label(change)]+=1
            sensitivity[k,'all_comparison','n']+=1; sensitivity[k,'all_comparison','different']+=label(change)!=label(bp(by,ay))
            sensitivity[k,'signature_collapse','n']+=1; sensitivity[k,'signature_collapse','different']+=label(change)!=label(bp(unique(b),unique(a)))
            if both:
                restricted=bp(med([r for r in b if r[1] in both]),med([r for r in a if r[1] in both])); sensitivity[k,'shared_broker_restrict','n']+=1; sensitivity[k,'shared_broker_restrict','different']+=label(change)!=label(restricted)
        for (s,a,ay),(m,b,by),(t,h,hy) in zip(obs,obs[1:],obs[2:]):
            if max(ix[m]-ix[s],ix[t]-ix[m])>3:continue
            prior=bp(med(b),med(a)); now=bp(med(h),med(b)); key=(k,label(prior),label(now)); triples[key]+=1
            if prior>EPS:
                same={v for _,v,_ in a if v}&{v for _,v,_ in b if v}&{v for _,v,_ in h if v}; case=dict(code=c,direction=k,start=s,mid=m,end=t,prior_bp=str(prior),current_bp=str(now),counts=f'{len(a)}/{len(b)}/{len(h)}',all_single=len(a)==len(b)==len(h)==1,common_broker=bool(same),state='stops' if now<=EPS else 'continues')
                cases.append(case)
    def flat(c):return {'|'.join(k) if isinstance(k,tuple) else k:v for k,v in sorted(c.items())}
    for k in DIRS:
        assert pairs[k,'short','n']==sum(pairs[k,'short',j] for j in ('up','flat','down'))
    return dict(counts=flat(counts),pairs=flat(pairs),triples=flat(triples),mixed=flat(mixed),sensitivity=flat(sensitivity)),cases

def main():
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('out');args=p.parse_args();out=Path(args.out).resolve();root=Path(__file__).resolve().parents[4]
    if out==root or root in out.parents:p.error('private output must be outside repository')
    out.mkdir(parents=True,exist_ok=True); result,cases=study(*load(args.archive));(out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    with (out/'cases_PRIVATE.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(cases[0]));w.writeheader();w.writerows(cases)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
