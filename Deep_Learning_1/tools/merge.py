import sys, os, re, shutil
# merge.py outdir name.md partdir1 partdir2 ...  (each partdir has part.md + images/)
out, name, parts = sys.argv[1], sys.argv[2], sys.argv[3:]
os.makedirs(os.path.join(out, 'images'), exist_ok=True)
n = 0; texts = []
for pd in parts:
    t = open(os.path.join(pd, 'part.md'), encoding='utf-8').read()
    mp = {}
    for fn in sorted(os.listdir(os.path.join(pd, 'images'))):
        n += 1; new = f'fig_{n:02d}{os.path.splitext(fn)[1]}'
        shutil.copy(os.path.join(pd, 'images', fn), os.path.join(out, 'images', new)); mp[fn] = new
    t = re.sub(r'\(images/([^)]+)\)', lambda m: f'(images/{mp.get(m.group(1), m.group(1))})', t)
    t = re.sub(r'!\[그림 \d+\]\(images/fig_(\d+)', lambda m: f'![그림 {int(m.group(1))}](images/fig_{m.group(1)}', t)
    texts.append(t.strip())
open(os.path.join(out, name), 'w', encoding='utf-8').write('\n\n---\n\n'.join(texts) + '\n')
