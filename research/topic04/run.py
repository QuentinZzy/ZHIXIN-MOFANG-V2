"""Reproduce frozen Topic04 research only. All data, case config and output are private."""
import argparse,csv,hashlib,subprocess,sys,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('data-dir','private-dir','out-dir'):p.add_argument('--'+arg,type=Path,required=True)
    a=p.parse_args(); data,private,out=[x.resolve() for x in (a.data_dir,a.private_dir,a.out_dir)]
    if not __debug__:p.error('Assertions must remain enabled.')
    repo=next((d for d in (ROOT,*ROOT.parents) if (d/'.git').exists()),ROOT)
    if out.exists() or any(out.is_relative_to(x) or x.is_relative_to(out) for x in (data,private,repo)):p.error('New output must be outside inputs, private configuration and repository.')
    if private.is_relative_to(repo):p.error('Private configuration must be outside repository.')
    manifest=private/'manifests/input_manifest.csv'; expected=rows(manifest)
    actual={}
    for f in data.glob('*.csv'):
        m=re.search(r'(\d{4}-\d{2}-\d{2})\.csv$',f.name)
        if not m or m[1] in actual:p.error('Unexpected or duplicate input date.')
        actual[m[1]]=sha(f)
    if actual!={r['date']:r['sha256'] for r in expected}:p.error('Frozen input hash mismatch.')
    cfg={k:private/'configs'/f'{k}.json' for k in ('v05','v07','closeout','validation')}
    if not all(x.is_file() for x in cfg.values()):p.error('Missing private case configuration.')
    baseline=rows(private/'manifests/expected_results.csv')
    out.mkdir(parents=True,exist_ok=False)
    jobs=[('01','v01/run_e01.py',[]),('02','v02/run_phase1.py',[]),('03','v03/run_joint.py',['--phase1-dir',out/'02']),('04','v04/run_joint_followup.py',['--v02',out/'02','--v03',out/'03']),('05','v05/run_v05.py',['--v02',out/'02','--case-config',cfg['v05']]),('07','v07/run_va.py',['--manifest',out/'02/input_manifest.csv','--case-config',cfg['v07'],'--validation-config',cfg['validation']]),('recovery','recovery/run_recovery.py',['--manifest',manifest,'--validation-config',cfg['validation']]),('closeout','recovery/run_closeout.py',['--manifest',manifest,'--prior-results',out/'recovery','--case-config',cfg['closeout'],'--validation-config',cfg['validation']])]
    audit=[]
    for stage,entry,args in jobs:
        with (out/(stage+'.log')).open('w',encoding='utf-8') as log:
            subprocess.run(list(map(str,[sys.executable,ROOT/'src'/entry,'--data-dir',data,'--out-dir',out/stage,*args])),stdout=log,stderr=subprocess.STDOUT,check=True)
        exp=[r for r in baseline if r['stage']==stage]
        for r in exp:
            f=out/stage/r['file'];actual_hash=sha(f) if f.is_file() else ''
            audit.append((stage,r['file'],r['sha256'],actual_hash,'PASS' if actual_hash==r['sha256'] else 'FAIL'))
        with (out/'reproduction_audit.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f);w.writerow(['stage','file','expected_sha256','actual_sha256','status']);w.writerows(audit)
        print(stage, len(exp), 'matched',sum(r[0]==stage and r[-1]=='PASS' for r in audit),flush=True)
        if any(r[-1]=='FAIL' for r in audit):raise SystemExit('Frozen output mismatch; inspect privately.')
    if len(audit)!=len(baseline):raise SystemExit('Incomplete expected results inventory.')
    # R04: separate the observed columns and the later-observation columns; preserve the frozen CSV field text.
    with (out/'recovery/R04_asof_landmarks.csv').open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f); records=list(reader); fields=reader.fieldnames
    key=['wave','code','landmark','date']; cut=fields.index('complete')
    for name,columns in [('R04_features_only.csv',fields[:cut]),('R04_outcomes_only.csv',key+fields[cut:])]:
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(records)
    print('PASS',len(audit),'CSV hashes; V0.1 has no frozen output baseline.',flush=True)
if __name__=='__main__':main()
