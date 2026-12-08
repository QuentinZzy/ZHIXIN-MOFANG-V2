"""Verify local E01 frozen outputs; never uploads data."""
from pathlib import Path
import argparse, hashlib
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out-dir',type=Path,required=True)
a=p.parse_args()
expected={
'ZXMF_V2_E01_aggregate_V1.0_corrected.csv':'4163cde4bb64f4cdef8b283973808596faa780143c1d41c992a7cd446a142ef2',
'ZXMF_V2_E01_behavior_profiles.csv':'0e00394ce88d85357041f52a910cd10ff9e5ba8db0ba86f402d990a28991706b',
}
ok=True
for name,digest in expected.items():
    f=a.out_dir/name
    match=f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest()==digest
    print(('PASS' if match else 'FAIL'),name)
    ok &= match
raise SystemExit(0 if ok else 1)
