import re, math, json, sys, hashlib
from pathlib import Path
from collections import defaultdict

def audit(path):
    blocks = []
    for line in path.read_text(encoding='utf8',errors='replace').splitlines():
        b = re.search(r'HTP_OP_TIMING graph_compute_us=\d+ nodes=(\d+)',line)
        if b:
            blocks.append((int(b[1]),[]))
        if blocks and ' profile-op ' in line and '|usec ' in line:
            p = line.split(' profile-op ')[1].split('|')
            if p[0] != 'OPBATCH':
                blocks[-1][1].append((p,int(line.split('|usec ')[1].split()[0])))
    verify = [ops for n,ops in blocks if n!=691][60:]
    side = [ops for ops in verify if any(p[1].startswith('fc.weight ') for p,t in ops)]
    assert len(side)==42
    target = [ops for ops in verify if not any(p[1].startswith('fc.weight ') for p,t in ops)]
    draft = [ops for n,ops in blocks if n==691]
    assert len(verify)==630 and len(draft)==42
    result = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    for group,graphs in [('verify',verify),('target',target),('capture',side),('draft',draft)]:
        rows = defaultdict(list)
        total = 0
        for ops in graphs:
            for p,t in ops:
                total += t
                if 'MUL_MAT' not in p[0]:
                    continue
                role = re.sub(r'blk\.\d+\.','',p[1].split()[0])
                rows[p[0],role,p[2],p[3],p[5]].append(t)
        out = []
        for (op,role,shape,types,kernel),ts in rows.items():
            dims = [list(map(int,x.split(':'))) for x in re.split(' x | -> ',shape)]
            fmt = re.split(' x | -> ',types)
            assert len(dims)==len(fmt)
            weights = [a for a,b in zip(dims,fmt) if b.startswith('q')]
            if not weights: weights = dims[:1]
            assert all(b in ['q4_0','q6_K','f16','f32'] for b in fmt), (shape,types)
            k = weights[0][0]
            n = [a[1] for a in weights]
            m = dims[len(weights)][1]
            w = sum(math.prod(d)*{'q4_0':18/32,'q6_K':210/256,'f16':2,'f32':4}[f] for d,f in zip(weights,fmt))
            packed = sum(math.prod(d)*{'q4_0':640/1024,'q6_K':896/1024,'f16':2,'f32':4}[f] for d,f in zip(weights,fmt))
            a = sum(math.prod(d)*int(f[1:])//8 for d,f in zip(dims[1:],fmt[1:]) if f.startswith('f'))
            calls = len(ts)/42
            ms = sum(ts)/42000
            row = dict(op=op,role=role,M=m,N=n,K=k,shape=shape,types=types,kernel=kernel,count=len(ts),calls=calls,us=sum(ts)/len(ts),ms=ms,weight=w,packed=packed,activation=a)
            for label,b in [('W',w),('WA',w+a),('PA',packed+a)]:
                row[label] = dict(GBs=b*calls/ms/1e6,**{str(g):max(0,ms-b*calls/g/1e6) for g in [66,69]})
            out.append(row)
        out.sort(key=lambda x:-x['WA']['69'])
        result[group] = dict(op_ms=total/42000,mat_ms=sum(r['ms'] for r in out),rows=out,
            gaps={l:{g:sum(r[l][g] for r in out) for g in ['66','69']} for l in ['W','WA','PA']})
    return result

for arg in sys.argv[1:]:
    path = Path(arg)
    res = audit(path)
    name = path.stem if path.stem!='err' else path.parents[1].name
    Path('logs',name+'.audit.json').write_text(json.dumps(res,indent=2))
    v = res['target']
    print('ledger',[(k,res[k]['op_ms'],len(res[k]['rows'])) for k in ['verify','target','capture','draft']])
    print(name,v['op_ms'],v['mat_ms'],v['gaps'])
    for r in v['rows']:
        print(r['role'],r['N'],r['calls'],*[round(x,4) for x in [r['ms'],r['W']['GBs'],r['WA']['GBs'],r['PA']['GBs'],r['WA']['69']]])

