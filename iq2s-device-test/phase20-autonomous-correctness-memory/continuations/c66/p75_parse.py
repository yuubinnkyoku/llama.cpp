import re, collections
src = r'D:/ghq/github.com/yuubinnkyoku/llama.cpp-c61/iq2s-device-test/phase20-autonomous-correctness-memory/continuations/c66/p75t-stderr.txt'
pat = re.compile(r'ggml-sched-split id (\d+) backend (\S+) nodes (\d+) avg_us (\d+) calls (\d+) sync_us (\d+) copy_us (\d+) compute_us (\d+)')
rows = []
for line in open(src, encoding='utf-8', errors='ignore'):
    m = pat.search(line)
    if m:
        rows.append(dict(id=int(m.group(1)), be=m.group(2), nodes=int(m.group(3)), avg=int(m.group(4)), calls=int(m.group(5)), sync=int(m.group(6)), copy=int(m.group(7)), comp=int(m.group(8))))
print('rows', len(rows), 'graphs', rows[0]['calls'] if rows else 0, 'splits', max(r['id'] for r in rows) + 1 if rows else 0)
# one graph snapshot (first 652 splits)
by = collections.defaultdict(lambda: dict(n=0, avg=0, sync=0, copy=0, comp=0, nodes=0))
for r in rows:
    d = by[r['be']]
    d['n'] += 1; d['avg'] += r['avg']; d['sync'] += r['sync']; d['copy'] += r['copy']; d['comp'] += r['comp']; d['nodes'] += r['nodes']
graphs = rows[0]['calls'] if rows else 1
for be, d in by.items():
    print(be, 'splits', d['n'], 'avg_us_sum', d['avg'], 'sync_sum', d['sync'], 'copy_sum', d['copy'], 'comp_sum', d['comp'], 'nodes_sum', d['nodes'])
print('per graph:')
for be, d in by.items():
    print(be, 'comp_ms', round(d['comp']/graphs/1000, 1), 'sync_ms', round(d['sync']/graphs/1000, 1), 'copy_ms', round(d['copy']/graphs/1000, 1), 'total_ms', round(d['avg']/graphs/1000, 1))
# top CPU splits by avg
cpu = [r for r in rows if r['be'] == 'CPU']
top = sorted(cpu, key=lambda r: -r['avg'])[:8]
print('top CPU splits:')
for r in top:
    print(r['id'], 'nodes', r['nodes'], 'avg_us', r['avg'], 'comp', r['comp'], 'sync', r['sync'])
# sync total vs compute total for CPU
cpu_comp = sum(r['comp'] for r in cpu) // graphs
cpu_sync = sum(r['sync'] for r in cpu) // graphs
print('CPU per graph: compute_s', cpu_comp/1e6, 'sync_s', cpu_sync/1e6)