"""Compare the files in this folder tree with the SHA-256 values in LOCK.txt. Run from the repository root."""
import hashlib,os
ok=bad=missing=0
for l in open('LOCK.txt',encoding='utf-8'):
    if l.strip() and l[0]!='#':
        h,f=l.split(maxsplit=1);f=f.strip()
        if not os.path.exists(f):missing+=1;print('missing',f)
        elif hashlib.sha256(open(f,'rb').read()).hexdigest()==h:ok+=1
        else:bad+=1;print('CHANGED',f)
print(ok,'match,',bad,'changed,',missing,'missing')
