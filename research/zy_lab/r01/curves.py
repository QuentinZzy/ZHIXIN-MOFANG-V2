import json,sqlite3
import pandas as pd
from io import StringIO
import requests,time
def collect(cache,db,folder):
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as con:
        local=pd.read_sql('select trade_date day,tenor_years term,yield_pct y from treasury_curve',con)
    rows=local.assign(curve='gov').to_dict('records')
    session=requests.Session()
    for day in pd.read_csv(cache/'daily_sha256.csv').date:
        if day<'2026-10-08':continue
        if day in set(local.day):continue
        path=folder/(day+'.html')
        if not path.exists():
            try: response=session.get('https://yield.chinabond.com.cn/cbweb-pbc-web/pbc/queryGjqxInfo',params=dict(locale='cn_ZH',workTime=day),timeout=12)
            except requests.RequestException:continue
            response.raise_for_status()
            path.write_bytes(response.content)
            time.sleep(.15)
        try: table=pd.read_html(StringIO(path.read_text(encoding='utf8')))[0]
        except ValueError:continue
        if day not in str(table.columns[0]):continue
        for _,v in table.iterrows():
            name={'中债国债收益率曲线':'gov','中债国开债收益率曲线':'cdb'}.get(v.iloc[0])
            if name:
                for col,y in v.iloc[1:].items():
                    if pd.notna(y):rows.append(dict(day=day,term=float(col[:-1])/(12 if col.endswith('月') else 1),y=float(y),curve=name))
    for r in json.loads((cache/'dcdb.json').read_text(encoding='utf8')):
        rows.append(dict(day=r['valuation_date'],term=r['curve_term'],y=r['yield'],curve='cdb'))
    a=pd.DataFrame(rows).drop_duplicates()
    assert not a.duplicated(['day','curve','term']).any()
    a.to_csv(folder/'curves.csv',index=False)
    print(a.groupby('curve').day.nunique())
