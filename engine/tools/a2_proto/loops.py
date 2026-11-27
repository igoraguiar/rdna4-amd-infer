import re, sys, collections
lines = open(sys.argv[1]).read().splitlines()
ins = []
for ln in lines:
    m = re.search(r'//\s*([0-9A-F]+):', ln)
    if m and ln.startswith('\t'): ins.append((int(m.group(1), 16), ln.strip()))
addr = [a for a, _ in ins]
for i, (a, t) in enumerate(ins):
    m = re.match(r's_cbranch_\w+\s.*<\w+\+0x([0-9a-f]+)>', t) or re.match(r's_branch\s.*<\w+\+0x([0-9a-f]+)>', t)
    if not m: continue
    base = addr[0] - 0  # function base resolution below
for i, (a, t) in enumerate(ins):
    m = re.search(r'<(\w+)\+0x([0-9a-f]+)>', t)
    if not m or not t.startswith('s_'): continue
    # find function base: first instruction address of function = address of label; approximate with objdump base
    pass
# simpler: use absolute: target = func_base + off; func_base from "<name>:" header lines
bases = {}
for ln in lines:
    m = re.match(r'([0-9a-f]+) <(\w+)>:', ln)
    if m: bases[m.group(2)] = int(m.group(1), 16)
for i, (a, t) in enumerate(ins):
    m = re.search(r'<(\w+)\+0x([0-9a-f]+)>', t)
    if not m or not (t.startswith('s_cbranch') or t.startswith('s_branch')): continue
    tgt = bases[m.group(1)] + int(m.group(2), 16)
    if tgt < a:
        j = addr.index(tgt) if tgt in addr else None
        if j is None: continue
        body = [x for _, x in ins[j:i+1]]
        nw = sum('v_wmma' in x for x in body)
        if nw == 0: continue
        c = collections.Counter(x.split()[0].replace('_e32','').replace('_e64','') for x in body)
        valu = sum(v for k, v in c.items() if k.startswith('v_') and 'wmma' not in k)
        salu = sum(v for k, v in c.items() if k.startswith('s_'))
        print(f"loop {tgt:x}-{a:x}: {len(body)} instr, wmma={nw} valu={valu} salu={salu} ds={sum(v for k,v in c.items() if k.startswith('ds_'))} global={sum(v for k,v in c.items() if k.startswith('global_'))}")
        if len(sys.argv) > 2: print('  ', ' '.join(f"{k}:{v}" for k, v in c.most_common(40)))
