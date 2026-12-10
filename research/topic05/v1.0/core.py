import pandas as pd, numpy as np, hashlib,re
from pathlib import Path
COL={'债券代码':'code','债券简称':'name','方向':'side','成交价':'y','中债估值':'v','估值修正久期（中债）':'d','剩余期限':'tenor','主体评级':'rating','所属交易市场':'market','债券类型':'type','更新时间':'time','到期日':'maturity'}
ATTR=['rating','maturity','market','type']
def load(data,manifest=None):
    files={}; audit=[]; rows=[];m=pd.read_csv(manifest,dtype={'date':str}) if manifest else None
    for f in sorted(Path(data).glob('*.csv')):
        match=re.search(r'\d{4}-\d{2}-\d{2}',f.name)
        if not match: continue
        day=match.group(); sha=hashlib.sha256(f.read_bytes()).hexdigest()
        if m is not None:
            sel=m[m.date.eq(day)]
            if sel.empty or sha!=sel.iloc[0].sha256: continue
        if day in files:
            if files[day]!=sha: raise ValueError('Conflicting files for '+day)
            continue
        files[day]=sha;r=pd.read_csv(f,dtype=str,keep_default_na=False).rename(columns=COL)
        assert set(COL.values())<=set(r.columns),f.name
        if m is not None: assert len(r)==int(sel.iloc[0].rows)
        rows.append(r[list(COL.values())].assign(date=pd.Timestamp(day)));audit.append(dict(date=day,rows=len(r),sha256=sha))
    if m is not None: assert set(files)==set(m.date),'missing frozen input'
    if not rows: raise ValueError('No CSV inputs')
    raw=pd.concat(rows,ignore_index=True)
    for c in ['y','d','v']:raw[c]=pd.to_numeric(raw[c],errors='coerce')
    raw.maturity=pd.to_datetime(raw.maturity,errors='coerce')
    v=raw[raw.date.dt.weekday.lt(5)&raw.tenor.str.fullmatch(r'\d+(?:\.\d+)?[YD]',na=False)&raw.y.gt(0)&raw.d.gt(0)&(raw.maturity.isna()|raw.maturity.gt(raw.date))].copy()
    k=['code','date'];D=v.groupby(k).agg(y=('y','median'),d=('d','median'),n=('y','size'))
    for side in ['TKN','GVN']:D=D.join(v[v.side.eq(side)].groupby(k).y.median().rename(side.lower()))
    D=D.join(v[v.v.gt(0)].groupby(k).agg(paired_y=('y','median'),valuation=('v','median')));D['gap']=(D.paired_y-D.valuation)*100
    D=D.join(v.sort_values('time',kind='stable').drop_duplicates(k,keep='last').set_index(k)[ATTR+['name']]).reset_index()
    ix={pd.Timestamp(d):i for i,d in enumerate(sorted(D.date.unique()))};D['i']=D.date.map(ix)
    B={c:x.sort_values('date').set_index('date') for c,x in D.groupby('code')};daily={d:x.set_index('code') for d,x in D.groupby('date')}
    return D,B,daily,ix,pd.DataFrame(audit),(len(raw),raw.code.nunique(),len(v))
def ref(b,z,day,ix,window=10):
    h=b[(b.i<ix[day])&(b.i>=ix[day]-window)]
    ok=len(h)>=2 and all(pd.notna(z[c]) and z[c]!='' and h[c].eq(z[c]).all() for c in ATTR)
    return h,(float(h.y.min()),float(h.y.median()),float(h.y.max())) if ok else (np.nan,)*3

def write(df,path):pd.DataFrame(df).to_csv(path,index=False,encoding='utf-8-sig',float_format='%.10g')
