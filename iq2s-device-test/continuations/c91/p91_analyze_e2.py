import re

lines = open(r"..\c89\logs\short\e2\cli.err", errors="replace").read().splitlines()
batch = []
for i, l in enumerate(lines):
    if 'OPBATCH' in l:
        m = re.search(r'n-ops (\d+).*usec (\d+) cycles (\d+) start (\d+) mhz ([\d.]+)', l)
        if m:
            batch.append((i, int(m.group(1)), int(m.group(2)), int(m.group(3))))
print("total batches", len(batch))
big = [b for b in batch if b[1] > 100]
print("big", [(b[1], b[2], b[3]) for b in big])
for k, b in enumerate(batch):
    if b[1] > 100:
        print("index", k, "n", b[1], "usec", b[2])
        for j in range(max(0, k - 2), min(len(batch), k + 4)):
            print("   ", j, batch[j][1], batch[j][2])
for i, l in enumerate(lines):
    m = re.search(r'n-ops (\d+)', l)
    if 'OPBATCH' in l and m and int(m.group(1)) > 100:
        print("line", i, l[:160])
        print("prev", lines[i - 1][:160])
        break
print("cli.err lines", len(lines))
