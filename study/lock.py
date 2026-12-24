"""Write LOCK.txt. Run only after both authors approve PROTOCOL.md: python lock.py --approved"""
import sys,os,hashlib,datetime;HERE=os.path.dirname(os.path.abspath(__file__));ROOT=os.path.join(HERE,'..');sys.path.insert(0,HERE);import data
if '--approved' not in sys.argv:sys.exit('Not locked. Pass --approved after both authors approve PROTOCOL.md.')
o=os.path.join(ROOT,'LOCK.txt')
if os.path.exists(o):sys.exit('LOCK.txt exists already. Nothing was changed.')
if 'Status: DRAFT' in open(os.path.join(ROOT,'PROTOCOL.md'),encoding='utf8').read():sys.exit('PROTOCOL.md still says DRAFT. Update its status line first.')
F=['PROTOCOL.md','ENVIRONMENT.txt']+['study/'+f for f in('GUARANTEE.md','methods.py','forecasters.py','data.py','run_study.py','analyse.py','test_methods.py','check_guarantee.py','lock.py')]+[f'data_raw/ts/P/{n}.npz' for n in data.DISCOVERY]+[f'data_raw/ts/PJ/{n}.npz' for n in data.CONFIRMATION]
L=[hashlib.sha256(open(os.path.join(ROOT,f),'rb').read()).hexdigest()+'  '+f for f in F]
open(o,'w',encoding='utf8').write(f'# Locked {datetime.datetime.now().astimezone().isoformat(timespec="seconds")}\n'+'\n'.join(L)+'\n');print(len(F),'files locked')
