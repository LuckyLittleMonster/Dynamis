import re,sys
lines=open(sys.argv[1]).read().split('\n')
# bucket by 0x400 address blocks: count LDL, STL, UTCHMMA, LDTM, STS, SETMAXREG, FILL
pat=re.compile(r'/\*([0-9a-f]+)\*/\s+(.*?);')
rows=[]
for l in lines:
    m=pat.search(l)
    if m: rows.append((int(m.group(1),16), m.group(2)))
B=int(sys.argv[2],16) if len(sys.argv)>2 else 0x1000
from collections import OrderedDict
bk=OrderedDict()
keys=['UTMALDG','UBLKCP','LDL','STL','FILL','UTCHMMA','LDTM','STTM','STS','LDS','SETMAXREG','SYNCS','LDG','BAR']
for a,ins in rows:
    b=a//B
    d=bk.setdefault(b,{k:0 for k in keys}|{'n':0})
    d['n']+=1
    for k in keys:
        if k in ins.split(' ')[0] or (k=='FILL' and 'FILL' in ins) or (k=='SETMAXREG' and 'SETMAXREG' in ins): d[k]+=1
for b,d in bk.items():
    if any(d[k] for k in keys if k not in ('LDS','STS','SYNCS','BAR','LDG')) :
        print(hex(b*B), d['n'], ' '.join(f'{k}={d[k]}' for k in keys if d[k]))
