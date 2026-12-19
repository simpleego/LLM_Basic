import re, sys, os, subprocess, hashlib
from bs4 import BeautifulSoup, NavigableString, Tag
src, outdir = sys.argv[1], sys.argv[2]
imgdir = os.path.join(outdir, 'images'); os.makedirs(imgdir, exist_ok=True)
s = BeautifulSoup(open(src, encoding='utf-8'), 'html.parser')
art = s.select_one('.tt_article_useless_p_margin') or s.select_one('.contents_style') or s.select_one('.entry-content')
if art.find_parent('template'): art = BeautifulSoup(str(art), 'html.parser').find()  # TemplateString text is skipped by get_text
for _x in art(['script', 'style', 'noscript']): _x.decompose()
title = s.find('meta', property='og:title')['content'] if s.find('meta', property='og:title') else s.title.get_text()
URL = s.find('meta', property='og:url')['content'] if s.find('meta', property='og:url') else ''

MATH = re.compile(r'(\$\$.*?\$\$|\$[^$\n]+?\$|`[^`\n]+`)', re.S)
def esc_plain(t):
    t = t.replace('\\', '\\\\')
    t = t.replace('*', '\\*')
    t = re.sub(r'(?<![A-Za-z0-9])_|_(?![A-Za-z0-9])', r'\\_', t)
    t = re.sub(r'<(?=[A-Za-z/!])', '&lt;', t)
    return t
def esc(t):
    # protect math and inline code
    parts = MATH.split(t)
    out = []
    for i, p in enumerate(parts):
        if i % 2 == 1:
            if p.startswith('`'):
                p = '`' + p.strip('`').strip() + '`'
            out.append(p)
        else:
            out.append(esc_plain(p))
    return ''.join(out)

def inline(node):
    """Return markdown-ish raw text (unescaped markers inserted as \x01..)."""
    res = []
    for c in node.children:
        if isinstance(c, NavigableString):
            res.append(str(c))
        elif c.name == 'br':
            res.append('\x02')
        elif c.name in ('b', 'strong'):
            t = inline(c)
            if t.strip():
                lead = t[:len(t)-len(t.lstrip())]; trail = t[len(t.rstrip()):]
                res.append(lead + '\x03' + t.strip() + '\x03' + trail)
        elif c.name in ('i', 'em'):
            t = inline(c)
            if t.strip(): res.append('\x04' + t.strip() + '\x04')
        elif c.name == 'a':
            t = inline(c).strip() or c.get('href', '')
            res.append('\x05' + t + '\x06' + c.get('href', '') + '\x07')
        elif c.name == 'code':
            res.append('`' + c.get_text() + '`')
        else:
            res.append(inline(c))
    return ''.join(res)

def finish(raw, cell=False):
    raw = raw.replace('\xa0', ' ')
    # normalise inline-code spans like "` x `"
    raw = re.sub(r'`\s*([^`\n]*?)\s*`', lambda m: '`' + m.group(1) + '`', raw)
    raw = re.sub(r'[ \t\r\n]+', ' ', raw) if not raw.strip().startswith('$$') else raw.strip()
    t = esc(raw.strip())
    # links: text escaped, restore markers
    t = re.sub(r'\x05(.*?)\x06(.*?)\x07', lambda m: '[' + m.group(1) + '](' + m.group(2).replace('\\_','_').replace('\\\\','\\') + ')', t)
    PUN = r'[!-/:-@\[-`{-~“”‘’『』「」()]'
    def bold(m):
        inner = m.group(1)
        if re.match(PUN, inner[0]) or re.match(PUN, inner[-1]) or '$' in inner:
            return '<strong>' + inner + '</strong>'
        return '**' + inner + '**'
    t = re.sub(r'\x03(.+?)\x03', bold, t)
    t = t.replace('\x03', '').replace('\x04', '*')
    t = re.sub(r'\*\*\s*\*\*', '', t)
    t = t.replace('\x02', '<br>' if cell else '  \n')
    if cell: t = t.replace('|', '\\|')
    return t.strip()

def guess_lang(code):
    nocomment = re.sub(r'#.*', '', code)
    kw = re.search(r'(^|\n)\s*(def |class |import |from |return\b|if .*:|for .*:)|self\.|torch\.|nn\.', code)
    if not kw and re.search(r'[^\x00-\x7f]', nocomment):
        return 'text'
    if re.search(r'[→─┐┘⊗⊙√σ·]', code) or re.match(r'\s*\d+\.\s', code) or code.strip().startswith('torch.Size'):
        return 'text'
    if re.search(r'(^|\n)\s*(def |class |import |from |return\b|if .*:|for .*:)|self\.|torch\.|nn\.|\w+\s*=\s*\S', code):
        return 'python'
    if re.search(r'\w+\(.*\)\s*$', code.strip()) and not re.search(r'[가-힣]', code):
        return 'python'
    return 'text'

FIX_MATH = {
 r'\frac{Q K^T}{\sqrt{d}))V$$': r'\frac{Q K^T}{\sqrt{d}}))V$$',
}
imgs_n = [0]; img_log = []
def get_img(url, alt):
    imgs_n[0] += 1
    n = imgs_n[0]
    ext = os.path.splitext(url.split('?')[0])[1] or '.png'
    fn = f'fig_{n:02d}{ext}'
    path = os.path.join(imgdir, fn)
    r = subprocess.run(['curl', '-sSL', '-f', '-A', 'Mozilla/5.0', '-e', URL or 'https://tistory.com/', '-o', path, url])
    ok = r.returncode == 0 and os.path.exists(path) and os.path.getsize(path) > 200
    if ok and ext.lower() not in ('.png', '.jpg', '.jpeg', '.gif', '.webp', '.svg'):
        head = open(path, 'rb').read(16)
        real = '.png' if head.startswith(b'\x89PNG') else '.jpg' if head[:3] == b'\xff\xd8\xff' else '.gif' if head[:4] == b'GIF8' else '.webp' if head[8:12] == b'WEBP' else '.png'
        fn = f'fig_{n:02d}{real}'; os.replace(path, os.path.join(imgdir, fn))
    img_log.append((fn, ok, url))
    target = f'images/{fn}' if ok else url
    import html as _h; alt = re.sub(r'\s+', ' ', _h.unescape(alt or f'그림 {n}')).strip().replace('[', '').replace(']', '').replace('`', '')
    return f'![{alt}]({target})'

def figure(f):
    cap = ' '.join(c.get_text(' ', strip=True) for c in f.find_all('figcaption'))
    lines = []
    spans = [sp for sp in f.find_all('span') if sp.get('data-url')]
    srcs = [sp['data-url'] for sp in spans] or [i['src'] for i in f.find_all('img')]
    for i, u in enumerate(srcs):
        alt = (spans[i].get('data-alt') if i < len(spans) else None) or cap
        lines.append(get_img(u, alt))
    out = '\n'.join(lines)
    if cap: out += '\n\n*' + esc(re.sub(r'\s+', ' ', cap.replace('`', '')).strip()) + '*'
    return out

def table(t):
    rows = []
    for tr in t.find_all('tr'):
        rows.append([finish(inline(td), cell=True) for td in tr.find_all(['td', 'th'])])
    w = max(len(r) for r in rows)
    rows = [r + [''] * (w - len(r)) for r in rows]
    md = ['| ' + ' | '.join(rows[0]) + ' |', '|' + '---|' * w]
    md += ['| ' + ' | '.join(r) + ' |' for r in rows[1:]]
    return '\n'.join(md)

blocks = []
def walk(node):
    for c in node.children:
        if isinstance(c, NavigableString):
            if c.strip(): blocks.append(esc(c.strip()))
            continue
        n = c.name
        if n in ('h1', 'h2', 'h3', 'h4', 'h5'):
            lvl = {'h2': 1, 'h3': 2, 'h4': 3, 'h1': 1, 'h5': 4}[n]
            txt = re.sub(r'\s+', ' ', c.get_text().replace('\xa0', ' ')).strip()
            if not txt: continue
            m = re.match(r'(\d+(?:\.\d+)*)\s', txt + ' ')
            if m and '.' in m.group(1): lvl = m.group(1).count('.') + 1
            elif re.match(r'\d+장', txt): lvl = 1
            blocks.append('#' * lvl + ' ' + esc(txt))
        elif n == 'p':
            if c.find('figure') or c.find('img'):
                walk(c); continue
            raw = inline(c)
            for k, v in FIX_MATH.items(): raw = raw.replace(k.replace(' ', '\xa0'), v).replace(k, v)
            t = finish(raw)
            if t: blocks.append(t)
        elif n == 'pre':
            code = c.get_text().replace('\xa0', ' ').rstrip('\n')
            code = '\n'.join(l.rstrip() for l in code.split('\n'))
            fence = '````' if '```' in code else '```'
            blocks.append(f'{fence}{guess_lang(code)}\n{code}\n{fence}')
        elif n == 'table':
            blocks.append(table(c))
        elif n == 'figure':
            blocks.append(figure(c))
        elif n in ('ul', 'ol'):
            items = []
            for i, li in enumerate(c.find_all('li', recursive=False), 1):
                items.append(('- ' if n == 'ul' else f'{i}. ') + finish(inline(li)))
            blocks.append('\n'.join(items))
        elif n == 'hr':
            blocks.append('---')
        elif n == 'blockquote':
            inner = finish(inline(c)); blocks.append('\n'.join('> ' + l for l in inner.split('\n')))
        else:
            walk(c)
walk(art)
head = f'> 원문: [{esc(title)}]({URL})\n'
if not any(b.startswith('# ') for b in blocks): blocks.insert(0, '# ' + esc(title))
md = head + '\n' + '\n\n'.join(b for b in blocks if b.strip()) + '\n'
md = re.sub(r'\n{3,}', '\n\n', md)
open(os.path.join(outdir, sys.argv[3]), 'w', encoding='utf-8').write(md)
for l in img_log: print(l[0], l[1])
