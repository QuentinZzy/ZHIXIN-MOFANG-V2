"""Independent pandas follow-up verification; run after R04 reference verifier."""
import csv,io,re,sys,zipfile
from pathlib import Path
import pandas as pd
archive,out,*files=sys.argv[1:];out=Path(out);frames=[]
with zipfile.ZipFile(archive) as z:
    for n in z.namelist():
        m=re.search(r'/02_data/raw_snapshot/[^/]*?(\d{4}-\d{2}-\d{2})\.csv$',n)
        if m:
            f=pd.read_csv(io.BytesIO(z.read(n)),dtype=str,encoding='utf-8-sig');f['day']=m[1];frames.append(f)
for file in files:
    b=Path(file).read_bytes()
    try:s=b.decode('utf-8-sig')
    except UnicodeDecodeError:s=b.decode('gb18030')
    f=pd.read_csv(io.StringIO(s),dtype=str);f['day']=re.search(r'\d{4}-\d{2}-\d{2}',Path(file).name)[0];frames.append(f)
raw=pd.concat(frames,ignore_index=True);assert len(raw)==61561
x=raw.rename(columns={'债券代码':'code','方向':'direction','成交价':'y','估值修正久期（中债）':'dur','剩余期限':'term','到期日':'maturity'})
x['y']=pd.to_numeric(x.y,errors='coerce');x['dur']=pd.to_numeric(x.dur,errors='coerce');x['date']=pd.to_datetime(x.day)
x=x[x.term.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&x.y.gt(0)&x.dur.gt(0)&pd.to_datetime(x.maturity,errors='coerce',format='mixed').gt(x.date)&x.code.notna()].copy()
assert (len(x),x[['day','code']].drop_duplicates().shape[0])==(46276,34101)
all_y=x.groupby(['day','code']).y.median().unstack('code');dm=x[x.direction.isin(['GVN','TKN'])].groupby(['day','code','direction']).y.median();dm={k:dm.xs(k,level='direction').unstack('code') for k in ['GVN','TKN']}
days=sorted(d for d in raw.day.unique() if d>='2026-10-08' and pd.Timestamp(d).weekday()<5);old=[d for d in days if d<='2026-12-04'];ix={d:i for i,d in enumerate(days)}
keys=['cohort','code','direction','start','anchor','end'];ev=pd.read_csv(out/'events_PRIVATE.csv').set_index(keys);assert len(ev)==235 and ev.index.is_unique

def sign(v):return 'unknown' if pd.isna(v) else 'up' if v>.5 else 'down' if v<-.5 else 'flat'
def check(file,cross):
    seen=set();count=0
    with (out/file).open(encoding='utf8') as f:
        for r in csv.DictReader(f):
            co,c,k,s,m,t=[r[q] for q in ('cohort','code','direction','start','anchor','event')];key=(co,c,k,s,m,t);assert key not in seen;seen.add(key);e=ev.loc[key];ds=days if cross or co=='new' else old;future=ds[ix[t]+1:ix[t]+4];base=all_y.loc[t,c];orig=all_y.loc[m,c]
            av=((all_y.loc[future,c]-base)*100).round(10).dropna();dv=((dm[k].loc[future,c]-dm[k].loc[t,c])*100).round(10).dropna();first=av.index[0] if len(av) else '';fd=dv.index[0] if len(dv) else '';v=av.iloc[0] if len(av) else None;w=dv.iloc[0] if len(dv) else None
            peers=((all_y.loc[first]-all_y.loc[t])*100).round(10).dropna().drop(c) if first else pd.Series(dtype=float);med=peers.median() if len(peers)>=20 else None
            expected={'state':e.state,'market_state':e.market_state,'market_rel':sign(e.all_extra),'dir_rel':sign(e.dir_extra),'peer_rel':sign(e.peer_extra),'available':len(future),'all_seen':len(av),'dir_seen':len(dv),'first_date':first,'first_bp':v,'first_state':sign(v),'any_up':bool(av.gt(.5).any()) if len(av) else None,'max_rise':av.max() if len(av) else None,'above_anchor':bool(((all_y.loc[av.index,c]-orig)*100).round(10).gt(.5).any()) if len(av) else None,'dir_date':fd,'dir_bp':w,'dir_state':sign(w),'next_market_n':len(peers),'next_market_med':med,'next_relative':sign(round(v-med,10) if med is not None else None)}
            for field,value in expected.items():
                if value is None:assert r[field]=='',(field,key,r[field])
                elif isinstance(value,str) or isinstance(value,bool):assert r[field]==str(value),(field,key,r[field],value)
                else:assert abs(float(r[field])-value)<1e-8,(field,key,r[field],value)
            count+=1
    expected_keys={key for key in ev.index if not cross or (key[0]=='old' and ix[key[-1]]>=len(old)-3)}
    assert seen==expected_keys
    print('PASS',file,count,'21 follow-up fields')
check('follow_PRIVATE.csv',False);check('crossing_PRIVATE.csv',True)
