import re, sys, os, base64
src = sys.argv[1]; d = os.path.dirname(src)
mime = {'.png':'image/png','.jpg':'image/jpeg','.jpeg':'image/jpeg','.gif':'image/gif','.webp':'image/webp'}
def rep(m):
    p = os.path.join(d, m.group(2)); e = os.path.splitext(p)[1].lower()
    return f'![{m.group(1)}](data:{mime.get(e,"image/png")};base64,{base64.b64encode(open(p,"rb").read()).decode()})'
t = re.sub(r'!\[([^\]]*)\]\((images/[^)]+)\)', rep, open(src, encoding='utf-8').read())
open(src[:-3] + '_이미지포함.md', 'w', encoding='utf-8').write(t)
