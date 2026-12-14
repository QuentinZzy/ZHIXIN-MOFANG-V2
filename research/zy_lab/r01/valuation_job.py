"""Bounded DM history job. Default command validates the plan only."""
from pathlib import Path
from datetime import date,timedelta
import csv,json,hashlib,math,os
HASH='edfe697f2932854a6281ef962d508ff8f1715a4e444451c211997a839c9c23e8'
FIELDS=['security_id','valuation_date','valuation_type','valuation_source','valuation_yield','valuation_net_price','end_day_valuation_full_price','valuation_modified_duration']
def plan(sample):
    assert hashlib.sha256(sample.read_bytes()).hexdigest()==HASH
    rows=list(csv.DictReader(sample.open(encoding='utf-8-sig')))
    assert len({r['code'] for r in rows})==len(rows)==200
    for offset in range(0,101,7):
        start=date(2026,8,26)+timedelta(days=offset)
        for b in range(1,5):
            codes=sorted(r['code'] for r in rows if int(r['batch'])==b)
            assert len(codes)==50
            yield codes,str(start),str(min(start+timedelta(days=6),date(2026,12,4)))
def validate(rows,codes,start,end):
    seen=set()
    for r in rows:
        key=tuple(r[k] for k in FIELDS[:4])
        if key in seen or key[0] not in codes or not start<=key[1]<=end or key[3]!='中债' or not key[2]:raise ValueError('invalid key')
        if any(not math.isfinite(float(r[k])) for k in FIELDS[4:]):raise ValueError('incomplete metrics')
        seen.add(key)
    if not seen:raise ValueError('empty batch')
    return len(seen)
def check_dates(rows, expected, codes, start, end):
    actual = {(r['security_id'], r['valuation_date']) for r in rows}
    missing = {(c, d) for c, d in expected if c in codes and start <= d <= end} - actual
    if missing:
        raise ValueError('expected security dates absent; review private cache')

def execute(tasks,folder,fetch,limit,expected=()):
    folder.mkdir(exist_ok=True,parents=True)
    lock=folder/'running.lock'
    with lock.open('x'):pass
    try:
        spent=folder/'attempts.txt'
        for codes,start,end in tasks:
            key=hashlib.sha256(json.dumps([codes,start,end,FIELDS]).encode()).hexdigest()
            dest=folder/(key+'.json')
            if dest.exists():
                packet=json.loads(dest.read_text(encoding='utf8'))
                if hashlib.sha256(json.dumps(packet['rows'],sort_keys=True).encode()).hexdigest()!=packet['sha']:raise ValueError('cache changed')
                validate(packet['rows'],codes,start,end)
                check_dates(packet['rows'],expected,codes,start,end)
                if packet['absent_codes']:raise RuntimeError('incomplete cached window')
                continue
            used=len(spent.read_text().splitlines()) if spent.exists() else 0
            if used>=limit:raise RuntimeError('budget exhausted')
            with spent.open('a') as log:log.write(key+'\n')
            rows=fetch(codes,start,end)
            validate(rows,codes,start,end)
            packet=dict(rows=rows,sha=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
                        absent_codes=sorted(set(codes)-{r['security_id'] for r in rows}),
                        observed_keys=len(rows),calendar_verified=False)
            tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(packet),encoding='utf8');tmp.replace(dest)
            check_dates(rows,expected,codes,start,end)
            if packet['absent_codes']:raise RuntimeError('missing securities: review cached response before continuing')
    finally:lock.unlink()
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('sample',type=Path);p.add_argument('folder',type=Path)
    p.add_argument('--expected-dates',type=Path,help='private CSV with code and day columns');p.add_argument('--authorized',action='store_true');p.add_argument('--limit',type=int,default=0);a=p.parse_args()
    tasks=list(plan(a.sample))
    print('windows',len(tasks))
    if a.authorized:
        if not 0<a.limit<=60 or Path(__file__).resolve().parents[3] in (a.folder.resolve(),*a.folder.resolve().parents):raise ValueError('invalid budget or destination')
        from dm_quant_api_client import DMQuantApiClient
        with DMQuantApiClient(app_key=os.environ['INNO_APP_KEY'],app_secret=os.environ['INNO_APP_SECRET'],pythonic=True) as client:
            def fetch(c,s,e):
                try:return client.post_data(data=dict(security_id_list=c,valuation_source=1,start_date=s,end_date=e,field_names=FIELDS),api_path='/dm-quant-func-service/api/v1/bond/valuation/data',return_type='dict')
                except Exception:raise RuntimeError('provider call failed') from None
            expected=set()
            if a.expected_dates:
                with a.expected_dates.open(encoding='utf-8-sig') as f:
                    expected={(r['code'],r['day']) for r in csv.DictReader(f)}
            if a.limit>1 and not expected:
                raise ValueError('verify expected security dates before multi-request collection')
            execute(tasks,a.folder,fetch,a.limit,expected)
