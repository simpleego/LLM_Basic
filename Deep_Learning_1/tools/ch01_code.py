import re, os, sys
md_path = sys.argv[1]; gh = sys.argv[2]
def ghsrc(name): return open(os.path.join(gh, name), encoding='utf-8').read().rstrip('\n')
def blk(code, out=None, src=None):
    s = ''
    if src: s += f'*소스: [WegraLee/deep-learning-from-scratch · ch01/{src}](https://github.com/WegraLee/deep-learning-from-scratch/blob/master/ch01/{src})*\n\n'
    s += f'```python\n{code}\n```'
    if out: s += f'\n\n실행 결과:\n\n```text\n{out}\n```'
    return s
R = {
1: blk('print(1-2)\nprint(4*5)\nprint(7/5)\nprint(3**2)', '-1\n20\n1.4\n9'),
2: blk('print(type(10))\nprint(type(2.718))\nprint(type("hello"))', "<class 'int'>\n<class 'float'>\n<class 'str'>"),
3: blk('x = 10\nprint(x)\nx = 100\nprint(x)\ny = 3.14\nprint(x * y)\nprint(type(x * y))', "10\n100\n314.0\n<class 'float'>"),
4: blk('a = [1, 2, 3, 4, 5]\nprint(a)\nprint(len(a))\nprint(a[0])\nprint(a[4])\na[4] = 99\nprint(a)', '[1, 2, 3, 4, 5]\n5\n1\n5\n[1, 2, 3, 4, 99]'),
5: blk('a = [1, 2, 3, 4, 5]\nprint(a)\nprint(len(a))\nprint(a[0])\nprint(a[4])\na[4] = 99\nprint(a)\nprint(a[0:2])\nprint(a[1:])\nprint(a[:3])\nprint(a[:-1])\nprint(a[:-2])',
       '[1, 2, 3, 4, 5]\n5\n1\n5\n[1, 2, 3, 4, 99]\n[1, 2]\n[2, 3, 4, 99]\n[1, 2, 3]\n[1, 2, 3, 4]\n[1, 2, 3]'),
6: blk("me = {'height': 180}\nprint(me['height'])\nme['weight'] = 70\nprint(me)", "180\n{'height': 180, 'weight': 70}"),
7: blk('hungry = True\nsleepy = False\nprint(type(hungry))\nprint(not hungry)\nprint(hungry and sleepy)\nprint(hungry or sleepy)', "<class 'bool'>\nFalse\nFalse\nTrue"),
8: blk('hungry = True\nif hungry:\n    print("I\'m hungry")\n\nhungry = False\nif hungry:\n    print("I\'m hungry")\nelse:\n    print("I\'m not hungry")\n    print("I\'m sleepy")', "I'm hungry\nI'm not hungry\nI'm sleepy"),
9: blk('for i in [1, 2, 3]:\n    print(i)', '1\n2\n3'),
10: blk('def hello():\n    print("Hello World!")\n\nhello()', 'Hello World!'),
11: blk('def hello(object):\n    print("Hello " + object + "!")\n\nhello("cat")', 'Hello cat!'),
12: '```text\n$ python hungry.py\nI\'m hungry!\n```\n\n*소스: [WegraLee/deep-learning-from-scratch · ch01/hungry.py](https://github.com/WegraLee/deep-learning-from-scratch/blob/master/ch01/hungry.py)* (원문 글에서는 직접 만든 스크립트로 `Hello cat!`을 출력했다)\n\n```python\n' + ghsrc('hungry.py') + '\n```',
13: blk('class 클래스이름:\n    def __init__(self, 인수, ...):    # 생성자\n        ...\n    def 메서드이름1(self, 인수, ...):  # 메서드 1\n        ...\n    def 메서드이름2(self, 인수, ...):  # 메서드 2\n        ...'),
14: blk(ghsrc('man.py'), 'Initilized!\nHello David!\nGood-bye David!', 'man.py'),
15: blk('import numpy as np\nx = np.array([1.0, 2.0, 3.0])\nprint(x)\nprint(type(x))', "[1. 2. 3.]\n<class 'numpy.ndarray'>"),
16: blk('import numpy as np\nx = np.array([1.0, 2.0, 3.0])\ny = np.array([2.0, 4.0, 6.0])\nprint(x + y)\nprint(x - y)\nprint(x * y)\nprint(x / y)\nprint(x / 2.0)', '[3. 6. 9.]\n[-1. -2. -3.]\n[ 2.  8. 18.]\n[0.5 0.5 0.5]\n[0.5 1.  1.5]'),
17: blk("import numpy as np\nA = np.array([[1, 2], [3, 4]])\nprint(A)\nprint(A.shape)\nprint(A.dtype)\n\nB = np.array([[3, 0], [0, 6]])\nprint(A + B)\nprint(A * B)\n\nprint(A * 10)", '[[1 2]\n [3 4]]\n(2, 2)\nint64\n\n[[ 4  2]\n [ 3 10]]\n[[ 3  0]\n [ 0 24]]\n\n[[10 20]\n [30 40]]'),
18: blk('import numpy as np\nA = np.array([[1, 2], [3, 4]])\nB = np.array([10, 20])\nprint(A * B)', '[[10 40]\n [30 80]]'),
19: blk("import numpy as np\nX = np.array([[51, 55], [14, 19], [0, 4]])\nprint(X)\nprint(X[0])     # 0행\nprint(X[0][1])  # (0,1) 위치의 원소\n\nfor row in X:\n    print(row)\n\nX = X.flatten()  # X를 1차원 배열로 변환(평탄화)\nprint(X)\nprint(X[np.array([0, 2, 4])])  # 인덱스가 0, 2, 4인 원소 얻기\n\nprint(X > 15)\nprint(X[X > 15])",
        '[[51 55]\n [14 19]\n [ 0  4]]\n[51 55]\n55\n[51 55]\n[14 19]\n[0 4]\n[51 55 14 19  0  4]\n[51 14  0]\n[ True  True False  True False False]\n[51 55 19]'),
20: '',
21: blk(ghsrc('simple_graph.py'), src='simple_graph.py'),
23: blk(ghsrc('sin_cos_graph.py'), src='sin_cos_graph.py'),
25: blk(ghsrc('img_show.py'), src='img_show.py') + '\n\n(원문 글은 현재 작업 디렉토리의 `lena.png`를 `imread(\'lena.png\')`로 읽었다)',
}
t = open(md_path, encoding='utf-8').read()
def rep(m):
    n = int(m.group(1)); return R.get(n, m.group(0))
t = re.sub(r'!\[[^\]]*\]\(images/fig_(\d+)\.png\)(\n\n\*현재 작업 디렉토리에 있다고 가정한\*)?', rep, t)
t = re.sub(r'\n{3,}', '\n\n', t)
t = t.replace('(위의 사진이 파이썬 스크립트 파일을 사용한 방식이다)', '(위의 코드가 파이썬 스크립트 파일을 사용한 방식이다)').replace('- 위 사진에서 Man', '- 위 코드에서 Man')
open(md_path, 'w', encoding='utf-8').write(t)
used = set(re.findall(r'images/(fig_\d+\.png)', t))
d = os.path.join(os.path.dirname(md_path), 'images')
for f in os.listdir(d):
    if f not in used: os.remove(os.path.join(d, f))
print(sorted(used))
