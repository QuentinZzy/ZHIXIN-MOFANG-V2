"""LAB06 R02: provisional issuer-name linkage and regional co-movement. Aggregate only."""
import sys,runpy,hashlib,zipfile,xml.etree.ElementTree as ET,re
from pathlib import Path
from collections import defaultdict,Counter
from decimal import Decimal as D
import pandas as pd
prior,archive,excel,expected_hash,*files=sys.argv[1:]
assert hashlib.sha256(Path(excel).read_bytes()).hexdigest()==expected_hash
sys.argv=['r01',archive,*files];z=runpy.run_path(prior);by,days,ix,fixed,wide,a,W,x,raw=(z[k] for k in ['by','days','ix','fixed','wide','a','W','x','raw'])
m=pd.read_excel(excel,sheet_name='去重后数据',dtype=str);assert len(m)==36400 and m['证券代码'].is_unique and m[['证券代码','公司名称']].notna().all().all()
# Exact full-code link only; issuer name is a provisional grouping label, not verified legal ID.
mp=dict(zip(m['证券代码'],m['公司名称'].str.strip()));urban=dict(zip(m['证券代码'],m['是否为城投']));assert all(mp.values());mapping=m.set_index('证券代码')['公司名称'].str.strip();assert mp==mapping.to_dict()
# Independent read of the supplied workbook's inline-string XML; never export private mapping.
ns='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}';xmlmap={};xmlurban={}
with zipfile.ZipFile(excel) as book:
    with book.open('xl/worksheets/sheet1.xml') as src:
        for _,row in ET.iterparse(src,events=('end',)):
            if row.tag!=ns+'row':continue
            values={re.match(r'[A-Z]+',cell.attrib['r'])[0]:''.join(v.text or '' for v in cell.iter(ns+'t')) for cell in row if cell.tag==ns+'c'}
            if row.attrib['r']=='1':assert (values['A'],values['B'],values['I'])==('证券代码','公司名称','是否为城投')
            else:
                c=values['A'];assert c not in xmlmap;xmlmap[c]=values['B'].strip();xmlurban[c]=values['I']
            row.clear()
assert xmlmap==mp and xmlurban==urban
allcodes=set().union(*(set(v) for v in by.values()));oldcodes=set().union(*(set(by[d]) for d in days if d<='2026-12-04'));newcodes=set().union(*(set(by[d]) for d in days if d>'2026-12-04'))
for label,codes in [('old_valid',oldcodes),('increment_valid',newcodes),('all_valid',allcodes)]:
    ids=codes&mp.keys();print('coverage',label,len(codes),len(ids),len({mp[c] for c in ids}),sum(urban[c]=='是' for c in ids))
# Frozen pools: reproduce historical SUP broad same-name cumulative-loss groups, restrict to mapped urban bonds.
pressure={'W1':'2026-10-30','W2':'2026-11-16','W3':'2026-11-26'};F=[]
for w,rs,re_,start,peak,end in W:
    pool=fixed[w];eligible={c for c in pool if urban.get(c)=='是'};print('fixed mapped urban',w,len(pool),len(eligible),len({mp[c] for c in eligible}))
    for t in [d for d in days if pressure[w]<=d<=end]:
        seen={c for c in eligible&by[t].keys() if pool[c][2]>t};loss={c:(by[t][c][0]-pool[c][0])*100*pool[c][1] for c in seen};gg=defaultdict(list)
        for c,l in loss.items():gg[mp[c]].append(l)
        pg=pd.DataFrame({'loss':{c:float(v) for c,v in loss.items()}}).join(mapping.rename('name'));groups=pg.groupby('name').loss.agg(['size',lambda s:(s>=20-1e-9).sum()]);assert set(gg)==set(groups.index)
        for name,v in gg.items():
            h=sum(l>=20 for l in v);assert (len(v),h)==tuple(groups.loc[name]);
            if len(v)>=2:F.append((w,'pressure' if t<=peak else 'repair',t,name,len(v),h))
for phase in ['pressure','repair']:
    q=[v for v in F if v[1]==phase];hit=[v for v in q if v[5]];print('fixed name groups',phase,len(q),len(hit),sum(v[4]==v[5] for v in hit),sum(v[4]>v[5] for v in hit),len({v[3] for v in q}))
# Adjacent endpoints: same-name groups and same-province groups. City tags from raw rows, not spreadsheet current address.
city=x.groupby(['day','code'])['地市'].agg(lambda s:next(iter(v)) if len(v:={str(k).strip() for k in s.dropna() if str(k).strip() not in z['na']})==1 else 'UNKNOWN').to_dict()
def st(vals,k):return z['state'](list(vals),k)
G=[];R=[];Q=[]
for i,t in enumerate(days):
    if t<='2026-10-08':continue
    s=days[i-1];co='old' if t<='2026-12-04' else 'increment';ch={c:(by[t][c][0]-by[s][c][0])*100 for c in by[t].keys()&by[s].keys()};market=st(ch.values(),20);p=((wide.loc[t]-wide.loc[s])*100).round(10).dropna();b=a.loc[s].loc[p.index];names=defaultdict(list);regions=defaultdict(list)
    for c in ch:
        if c in mp:names[mp[c]].append(c)
        v=by[s][c];key=(*v[3:7],v[-1],v[7]);
        if 'UNKNOWN' not in key:regions[key].append(c)
    for name,ids in names.items():
        assert set(ids)==set(p.index)&set(mapping.index[mapping.eq(name)])
        if len(ids)<2:continue
        v=[ch[c] for c in ids];h=sum(j>D('.5') for j in v);d=sum(j<D('-.5') for j in v);G.append((co,t,market,len(v),h,d,name))
    for key,ids in regions.items():
        k=['rating','market','kind','urban','db','province'];assert set(ids)==set(b.index[(b[k]==list(key)).all(axis=1)])
        if len(ids)<5:continue
        v=[ch[c] for c in ids];state=st(v,5);count=Counter(city[s,c] for c in ids if city[s,c]!='UNKNOWN');top=min(count,key=lambda k:(-count[k],k)) if count else '';rem=[c for c in ids if city[s,c] not in ('UNKNOWN',top)];state2=st([ch[c] for c in rem],5);assert state==z['ps'](p.loc[ids],5) and state2==z['ps'](p.loc[rem],5)
        namecount=Counter(mp[c] for c in ids if c in mp);topname=min(namecount,key=lambda k:(-namecount[k],k)) if namecount else '';rn=[c for c in ids if c in mp and mp[c]!=topname];state3=st([ch[c] for c in rn],5);assert state3==z['ps'](p.loc[rn],5)
        R.append((co,t,market,state,len(ids),max(count.values(),default=0),len(rem),state2,sum(namecount.values()),max(namecount.values(),default=0),len(rn),state3))
    Q.append((co,len(ch),sum(c in mp for c in ch)))
for co in ['old','increment']:
    q=[v for v in Q if v[0]==co];g=[v for v in G if v[0]==co];r=[v for v in R if v[0]==co];print('adjacent mapping',co,sum(v[1] for v in q),sum(v[2] for v in q),'name groups',len(g),'name count',len({v[6] for v in g}),'with up',sum(v[4]>0 for v in g),'all up',sum(v[4]==v[3] for v in g),'partial up',sum(0<v[4]<v[3] for v in g),'opposite',sum(v[4]>0 and v[5]>0 for v in g),'nonmarketup all up',sum(v[4]==v[3] and v[2]!='up' for v in g));print('region',co,len(r),Counter((v[2],v[3]) for v in r),'top city>=half',sum(2*v[5]>=v[4] for v in r),'city remaining',sum(v[6]>=5 for v in r),'city cross',Counter((v[3],v[7]) for v in r),'mapped name remaining',sum(v[10]>=5 for v in r),'name cross',Counter((v[3],v[11]) for v in r));print('region group sizes',Counter(v[4] for v in r))
print('PASS mapping exact codes, 68 original hashes, fixed name-group counts and regional groups')
