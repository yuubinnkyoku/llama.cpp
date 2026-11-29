import re, collections
src = r'D:/ghq/github.com/yuubinnkyoku/llama.cpp-c61/iq2s-device-test/phase20-autonomous-correctness-memory/continuations/c66/p75t-stderr.txt'
pat = re.compile(r'ggml-sched-split id (\d+) backend (\S+) nodes (\d+) avg_us (\d+) calls (\d+) sync_us (\d+) copy_us (\d+) compute_us (\d+)')
rows = []
for line in open(src, encoding='utf-8', errors='ignore'):
    m = pat.search(line)
    if m:
        rows.append(dict(id=int(m.group(1)), be=m.group(2), nodes=int(m.group(3)), avg=int(m.group(4)), sync=int(m.group(6)), copy=int(m.group(7)), comp=int(m.group(8))))
nsplits = max(r['id'] for r in rows) + 1
graphs = len(rows) // nsplits
print('rows', len(rows), 'splits', nsplits, 'graphs', graphs)
for g in range(graphs):
    grp = rows[g*nsplits:(g+1)*nsplits]
    cpu = [r for r in grp if r['be'] == 'CPU']
    htp = [r for r in grp if r['be'] != 'CPU']
    print('graph', g, 'nodes', sum(r['nodes'] for r in grp), 'CPU_comp_ms', round(sum(r['comp'] for r in cpu)/1000,1), 'CPU_sync_ms', round(sum(r['sync'] for r in cpu)/1000,1), 'HTP_comp_ms', round(sum(r['comp'] for r in htp)/1000,1))
# decode graphs = last graph(s): print top CPU splits of the last graph
g = graphs - 1
grp = rows[g*nsplits:(g+1)*nsplits]
cpu = [r for r in grp if r['be'] == 'CPU']
top = sorted(cpu, key=lambda r: -r['comp'])[:10]
print('last graph top CPU splits (id, nodes, comp_ms, sync_ms):')
for r in top:
    print(r['id'], r['nodes'], round(r['comp']/1000,1), round(r['sync']/1000,1))
print('last graph CPU sum comp_ms', round(sum(r['comp'] for r in cpu)/1000,1), 'sync_ms', round(sum(r['sync'] for r in cpu)/1000,1))