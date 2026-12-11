"""Isolated runner and archived-result consistency checks."""
import argparse, os, shutil, subprocess, sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent
SCRIPTS={'v01':'v01_experiment.py','v02':'v02_experiment.py','v03':'v03_certificate.py','v04':'verify_v04.py','v05':'verify_v05.py','v06':'verify_v06.py','v07':'verify_v07.py','v08':'audit_exact.py','v09':'v09_validation.py','figures':'figures.py','v16':'dissertation_case.py'}
def check():
    p=ROOT/'experiments/v09'
    d=pd.read_csv(p/'matched_all_methods.csv'); s=pd.read_csv(p/'margin_stress.csv')
    a=d[d.method.str.contains('-')]
    assert len(d)==7560 and len(a)==4320 and len(s)==1440
    assert len(d[['K','b','scenario','trial']].drop_duplicates())==1080
    assert len(s[['K','b','scenario','band','trial']].drop_duplicates())==480
    assert tuple(a[['common','count','known']].sum())==(92,2675,2735)
    assert s['count'].sum()==578
    for frame in (d,s):
        for c in ('common','count','known'):
            assert not ((frame[c]==1)&(frame.hit==0)).any()
    print('Archived counts and valid-input certificate outcomes match V16.')
    print('Matched: 7560; adaptive: 4320; common/count/known: 92/2675/2735; stress: 1440; count certificates: 578.')
def run(stage):
    target=ROOT/'outputs'/stage
    shutil.copytree(ROOT/'experiments'/stage,target,dirs_exist_ok=True)
    env=os.environ.copy(); env['MPLBACKEND']='Agg'
    subprocess.run([sys.executable,str(target/SCRIPTS[stage])],cwd=target,env=env,check=True)
    print('Output:',target)
if __name__=='__main__':
    p=argparse.ArgumentParser(); sp=p.add_subparsers(dest='action',required=True)
    sp.add_parser('check'); r=sp.add_parser('run'); r.add_argument('stage',choices=[*SCRIPTS,'all']); args=p.parse_args()
    if args.action=='check': check()
    else:
        for stage in (SCRIPTS if args.stage=='all' else [args.stage]):run(stage)
