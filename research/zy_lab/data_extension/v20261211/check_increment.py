"""Audit incremental CSVs and frozen-method holdout; print aggregates only.
Usage: python check_increment.py OLD_ARCHIVE NEW_CSV [NEW_CSV ...]
No changes to input, no upload of row-level data.
"""
import csv, datetime as dt, hashlib, io, re, sys
from collections import Counter, defaultdict
from decimal import Decimal as D
from statistics import median
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'lab02'/'r01'))
from run_lab02_r01 import load
COLS=['方向','债券简称','债券代码','剩余期限','成交价','中债估值','成交-中债(BP)','经纪商','行业','更新时间','票面利率(%)','到期日','主/债','省份','地市','区县','主体评级','债项评级','是否城投','估值修正久期（中债）','所属交易市场','债券类型']
EPS=D('.5'); CUT='2026-12-04'
def num(v):
    try:
        x=D(v);return x if x.is_finite() else None
    except (ArithmeticError,ValueError,TypeError):return None
def sign(v):return 'up' if v>EPS else 'down' if v< -EPS else 'flat'
def read_new(paths):
    panel=defaultdict(list); rawcodes=set(); audit=[]; extreme=set(); raw_total=0
    for p in sorted(map(Path,paths)):
        b=p.read_bytes();day=re.search(r'\d{4}-\d{2}-\d{2}',p.name)[0]
        try:s=b.decode('utf-8-sig');enc='utf-8-sig'
        except UnicodeDecodeError:s=b.decode('gb18030');enc='gb18030'
        r=csv.DictReader(io.StringIO(s));assert r.fieldnames[:22]==COLS and len(r.fieldnames)==23
        assert dt.datetime.strptime(r.fieldnames[22],'%Y/%m/%d').date()==dt.date.fromisoformat(day)
        n=Counter();dups=Counter();codes=set(); validcodes=set(); vd=Counter(); rawd=Counter()
        for row in r:
            n['raw']+=1;raw_total+=1;c=row['债券代码'];codes.add(c);rawcodes.add(c);rawd[row['方向']]+=1
            assert not row[r.fieldnames[22]]
            dups[tuple(row[k] for k in COLS)]+=1
            y=num(row['成交价']);v=num(row['中债估值']);g=num(row['成交-中债(BP)']);dur=num(row['估值修正久期（中债）']);term=row['剩余期限'];mat=dt.datetime.strptime(row['到期日'][:10].replace('/','-'),'%Y-%m-%d').date()
            n['gap_unknown']+=v is None or g is None
            n['gap_mismatch']+=y is not None and v is not None and g is not None and abs((y-v)*100-g)>D('.011')
            n['nonordinary']+=not bool(re.fullmatch(r'\d+(?:\.\d+)?[YD]',term));n['bad_dur']+=dur is None or dur<=0
            for col in ('地市','区县','主体评级','债项评级'):
                n['blank_'+col]+=not row[col].strip() or row[col].strip()=='--'
            if not re.fullmatch(r'\d+(?:\.\d+)?[YD]',term) or y is None or y<=0 or dur is None or dur<=0 or mat<=dt.date.fromisoformat(day) or not c:continue
            n['valid']+=1;vd[row['方向']]+=1;validcodes.add(c)
            if y>10: n['extreme_gt10']+=1;extreme.add((day,c))
            panel[day,c].append((row['方向'],y,row['经纪商'].strip(),row['更新时间'].strip()))
        n['duplicate']=sum(v-1 for v in dups.values());n['raw_codes']=len(codes);n['valid_codes']=len(validcodes)
        audit.append((day,enc,hashlib.sha256(b).hexdigest(),dict(n),dict(rawd),dict(vd)))
    return panel,audit,rawcodes,extreme

def evaluate(old,new,days,exclude=False):
    dates=[d for d in sorted(days) if d>='2026-10-08' and dt.date.fromisoformat(d).weekday()<5];ix={d:i for i,d in enumerate(dates)}
    allmed=defaultdict(dict);series=defaultdict(list)
    for (d,c),r in sorted({**old,**new}.items()):
        if d not in ix:continue
        if exclude and d>CUT:r=[row for row in r if row[1]<=10]
        if not r:continue
        allmed[d][c]=median(row[1] for row in r)
        for k in ('GVN','TKN'):
            ys=[row[1] for row in r if row[0]==k]
            if ys:series[c,k].append((d,median(ys)))
    daily=[]; counts=Counter()
    for s,t in zip(dates,dates[1:]):
        if t<=CUT:continue
        vals=[(allmed[t][c]-allmed[s][c])*100 for c in allmed[s].keys()&allmed[t].keys()]; cnt=Counter(map(sign,vals)); daily.append((s,t,len(allmed[s]),len(allmed[t]),len(vals),cnt['up'],cnt['flat'],cnt['down'],str(median(vals)) if vals else 'unknown'))
    oldlast=ix[CUT]
    for (c,k),obs in series.items():
        for j in range(1,len(obs)):
            s,a=obs[j-1];m,b=obs[j];prior=(b-a)*100
            if ix[m]-ix[s]>3 or prior<=EPS:continue
            nxt=obs[j+1] if j+1<len(obs) else None
            seen=nxt is not None and ix[nxt[0]]-ix[m]<=3
            if m<=CUT:
                if seen and nxt[0]<=CUT:continue
                counts[k,'old_unknown']+=1
                if oldlast-ix[m]<3:counts[k,'old_unknown_truncated']+=1
                if nxt and nxt[0]>CUT:
                    counts[k,'old_first_new_price']+=1
                    counts[k,'old_new_within_original_horizon' if seen else 'old_new_beyond_original_horizon']+=1
                    counts[k,'old_new_'+('stops' if (nxt[1]-b)*100<=EPS else 'continues')]+=1
                    if seen:counts[k,'old_within_'+('stops' if (nxt[1]-b)*100<=EPS else 'continues')]+=1
                continue
            counts[k,'new_total']+=1
            if seen:
                counts[k,'new_seen']+=1;counts[k,'new_'+('stops' if (nxt[1]-b)*100<=EPS else 'continues')]+=1
            else:
                counts[k,'new_unknown']+=1
                if len(dates)-1-ix[m]<3:counts[k,'new_unknown_truncated']+=1
    return daily,dict(sorted(counts.items()))

def main():
    old,days,_=load(sys.argv[1]); new,audit,codes,extreme=read_new(sys.argv[2:]);newdays=[a[0] for a in audit];assert len(set(newdays))==len(newdays) and not set(days)&set(newdays)
    print('AUDIT',*audit,sep='\n');print('INCREMENT',sum(a[3]['raw'] for a in audit),sum(map(len,new.values())),len(new),len({c for d,c in new}),len(codes),len({c for d,c in new}-{c for d,c in old}),len(extreme));print('COMBINED_VALID',sum(map(len,old.values()))+sum(map(len,new.values())),len(old)+len(new),len({c for d,c in old}|{c for d,c in new}))
    for exc in (False,True):
        d,c=evaluate(old,new,days+newdays,exc);print('exclude_y_gt10',exc,'DAILY',d);print('EPISODES',c)
if __name__=='__main__':main()
