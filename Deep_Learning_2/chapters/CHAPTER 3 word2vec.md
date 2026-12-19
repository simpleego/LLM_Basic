# CHAPTER 3 word2vec

> 『밑바닥부터 시작하는 딥러닝 2』 CHAPTER 3 강의자료

## 목차

- [참고 자료](#참고-자료)
- [핵심 키워드](#핵심-키워드)
- [학습 목표](#학습-목표)
- [교안](#교안)
  - [3-1 통계 기반 기법의 한계와 추론 기반 기법](#3-1-통계-기반-기법의-한계와-추론-기반-기법)
  - [3-2 신경망에 단어를 넣는 방법 원핫 벡터](#3-2-신경망에-단어를-넣는-방법-원핫-벡터)
  - [3-3 CBOW 모델의 추론](#3-3-cbow-모델의-추론)
  - [3-4 CBOW 모델의 학습](#3-4-cbow-모델의-학습)
  - [3-5 학습 데이터 준비](#3-5-학습-데이터-준비)
  - [3-6 SimpleCBOW 구현과 학습](#3-6-simplecbow-구현과-학습)
  - [3-7 확률로 다시 보는 CBOW](#3-7-확률로-다시-보는-cbow)
  - [3-8 skip-gram 모델](#3-8-skip-gram-모델)
  - [3-9 통계 기반과 추론 기반 비교](#3-9-통계-기반과-추론-기반-비교)
- [정리](#정리)
- [실습 문제](#실습-문제)
- [예제 코드](#예제-코드)
- [실행 방법](#실행-방법)
- [챕터 이동](#챕터-이동)

## 참고 자료

| 구분 | 링크 |
| --- | --- |
| 블로그 정리 (velog @cksgh0984) | [밑바닥부터 시작하는 딥러닝 2 Chapter 3. word2vec](https://velog.io/@cksgh0984/%EB%B0%91%EB%B0%94%EB%8B%A5%EB%B6%80%ED%84%B0-%EC%8B%9C%EC%9E%91%ED%95%98%EB%8A%94-%EB%94%A5%EB%9F%AC%EB%8B%9D-2-Chapter-3.-word2vec) |
| 공식 예제 코드 (원본) | [ch03 - deep-learning-from-scratch-2](https://github.com/oreilly-japan/deep-learning-from-scratch-2/tree/master/ch03) |
| 예제 코드 (이 저장소) | [code/ch03](../code/ch03) |

## 핵심 키워드

- 통계 기반 vs 추론 기반 기법
- 원핫 표현
- 맥락(context)과 타깃(target)
- CBOW 모델
- skip-gram 모델
- 가중치 행렬 = 단어의 분산 표현
- 확률적 관점에서 본 word2vec

## 학습 목표

이 장을 마치면 다음을 할 수 있어야 합니다.

1. 통계 기반 기법(2장)이 큰 말뭉치에서 왜 불리한지 설명할 수 있다.
2. 단어 ID를 원핫 벡터로 바꾸고, 원핫 벡터와 가중치 행렬의 곱이 "행 하나 꺼내기"라는 것을 설명할 수 있다.
3. CBOW 모델의 순전파·역전파 흐름을 그림과 코드로 설명할 수 있다.
4. 말뭉치에서 맥락과 타깃을 만들고 `SimpleCBOW`를 학습시킬 수 있다.
5. CBOW와 skip-gram의 차이를 확률식으로 비교할 수 있다.

## 교안

### 3-1 통계 기반 기법의 한계와 추론 기반 기법

2장에서는 말뭉치 전체를 훑어 **동시발생 행렬**을 만들고, PPMI로 다듬은 뒤 **SVD**로 차원을 줄여 단어 벡터를 얻었습니다. 이 방식은 직관적이지만 말뭉치가 커지면 문제가 생깁니다.

| 문제 | 설명 |
| --- | --- |
| 행렬 크기 | 어휘가 V개면 동시발생 행렬은 V × V. 어휘 100만 개면 1조 칸 |
| 계산 비용 | V × V 행렬에 SVD를 하면 계산량이 대략 O(V³) |
| 한 번에 처리 | 말뭉치 전체를 한꺼번에 봐야 하므로 나눠서 학습하기 어려움 |
| 추가 학습 | 새 단어·새 문장이 생기면 행렬을 다시 만들고 SVD를 다시 해야 함 |

**추론 기반 기법**은 발상을 바꿉니다. "주변 단어(맥락)가 주어졌을 때 가운데에 올 단어를 맞혀 보자"는 **추론 문제**를 신경망에게 풀게 하고, 그 과정에서 얻은 가중치를 단어 벡터로 씁니다. 신경망은 **미니배치**로 데이터를 조금씩 보며 학습하므로, 말뭉치가 아무리 커도 한 번에 메모리에 올릴 필요가 없습니다.

```mermaid
flowchart LR
    subgraph S["통계 기반 (2장)"]
        A1["말뭉치 전체"] --> A2["동시발생 행렬"] --> A3["PPMI + SVD"] --> A4["단어 벡터"]
    end
    subgraph I["추론 기반 (3장)"]
        B1["미니배치"] --> B2["신경망: 가운데 단어 맞히기"] --> B3["손실로 가중치 갱신"]
        B3 -- 반복 --> B1
        B3 --> B4["가중치 = 단어 벡터"]
    end
```

두 방식 모두 바탕에는 2장의 **분포 가설**("단어의 의미는 주변 단어가 정한다")이 있습니다. 차이는 그 정보를 **세어서** 얻느냐, **맞히면서** 얻느냐입니다.

### 3-2 신경망에 단어를 넣는 방법 원핫 벡터

신경망은 "say" 같은 문자열을 그대로 받을 수 없으므로 고정 길이 벡터로 바꿔야 합니다. 가장 간단한 방법이 **원핫(one-hot) 벡터**입니다. 어휘 수만큼 칸을 만들고, 해당 단어 ID 위치만 1, 나머지는 0으로 둡니다.

예제 문장 `You say goodbye and I say hello.`의 어휘 7개에 ID를 붙이면 다음과 같습니다.

| 단어 | ID | 원핫 벡터 |
| --- | --- | --- |
| you | 0 | `[1 0 0 0 0 0 0]` |
| say | 1 | `[0 1 0 0 0 0 0]` |
| goodbye | 2 | `[0 0 1 0 0 0 0]` |
| and | 3 | `[0 0 0 1 0 0 0]` |
| i | 4 | `[0 0 0 0 1 0 0]` |
| hello | 5 | `[0 0 0 0 0 1 0]` |
| . | 6 | `[0 0 0 0 0 0 1]` |

원핫 벡터 **c**(1 × 7)에 가중치 행렬 **W**(7 × 3)를 곱하면 결과는 1 × 3입니다. 1이 있는 칸이 하나뿐이므로, 이 곱은 사실상 **W에서 그 단어 ID 번째 행을 꺼내는 것**과 같습니다.

$$
\underbrace{[0\ 1\ 0\ 0\ 0\ 0\ 0]}_{\text{say의 원핫}}
\times
\begin{bmatrix}
w_{0} \\ \mathbf{w_{1}} \\ w_{2} \\ \vdots \\ w_{6}
\end{bmatrix}
= \mathbf{w_{1}}
$$

> **강의 포인트**: 이 성질 때문에 W의 각 행이 곧 각 단어의 벡터가 됩니다. 4장에서는 이 "행 꺼내기"를 행렬 곱 없이 처리하는 **Embedding 계층**으로 속도를 높입니다.

### 3-3 CBOW 모델의 추론

**CBOW(Continuous Bag-of-Words)**는 양옆의 맥락 단어로 가운데 **타깃** 단어를 맞히는 모델입니다. 윈도우 크기가 1이면 맥락은 왼쪽 1개, 오른쪽 1개입니다.

```text
you  [ say ]  goodbye      →  맥락: you, goodbye   타깃: say
```

모델 구조는 다음과 같습니다.

```mermaid
flowchart LR
    C0["맥락 1 원핫<br/>(1×V)"] -- "× W_in" --> H0["h0 (1×H)"]
    C1["맥락 2 원핫<br/>(1×V)"] -- "× W_in" --> H1["h1 (1×H)"]
    H0 --> AVG["평균<br/>h = (h0 + h1) / 2"]
    H1 --> AVG
    AVG -- "× W_out" --> S["점수 (1×V)"]
    S --> SM["Softmax<br/>단어별 확률"]
```

| 기호 | 크기 | 역할 |
| --- | --- | --- |
| V | 어휘 수 (예제: 7) | 입력·출력 벡터 길이 |
| H | 은닉층 뉴런 수 (예제: 3 또는 5) | 단어 벡터의 차원 |
| W_in | V × H | 입력 측 가중치. **두 맥락이 같은 W_in을 공유** |
| W_out | H × V | 출력 측 가중치 |

핵심은 세 가지입니다.

1. 맥락 단어 수만큼 입력층이 있지만 **가중치 W_in은 하나를 공유**합니다.
2. 은닉층은 각 입력층 결과의 **평균**입니다.
3. H를 V보다 훨씬 작게 잡습니다. 그래서 은닉층은 단어를 맞히는 데 필요한 정보를 **압축한 표현**이 됩니다. 이 압축된 표현이 우리가 원하는 분산 표현입니다.

[`cbow_predict.py`](../code/ch03/cbow_predict.py)는 학습 없이 이 순전파만 해 보는 예제입니다.

```python
c0 = np.array([[1, 0, 0, 0, 0, 0, 0]])  # you
c1 = np.array([[0, 0, 1, 0, 0, 0, 0]])  # goodbye

W_in = np.random.randn(7, 3)
W_out = np.random.randn(3, 7)

in_layer0 = MatMul(W_in)   # 두 계층이 같은 W_in을 사용
in_layer1 = MatMul(W_in)
out_layer = MatMul(W_out)

h0 = in_layer0.forward(c0)
h1 = in_layer1.forward(c1)
h = 0.5 * (h0 + h1)        # 평균
s = out_layer.forward(h)   # 7개 단어에 대한 점수
```

출력 `s`는 7개 단어 각각의 점수이고, 아직 학습 전이라 무작위 값입니다.

### 3-4 CBOW 모델의 학습

점수에 Softmax를 적용하면 확률이 되고, 정답(타깃) 원핫 벡터와 비교해 **교차 엔트로피 오차**를 구합니다. 1장에서 만든 `SoftmaxWithLoss` 계층을 그대로 씁니다.

```mermaid
flowchart LR
    S["점수"] --> SWL["Softmax with Loss"]
    T["타깃 원핫"] --> SWL
    SWL --> L["손실 L"]
    L -. "역전파" .-> SWL
    SWL -. "ds" .-> S
```

역전파는 순전파를 거꾸로 따라가면 됩니다. 주의할 곳은 두 군데입니다.

| 위치 | 순전파 | 역전파 |
| --- | --- | --- |
| 평균 노드 | h = 0.5 × (h0 + h1) | 들어온 기울기에 **0.5를 곱해** 두 갈래로 똑같이 보냄 |
| 공유 가중치 | 두 MatMul이 같은 W_in 사용 | 각 계층이 W_in의 기울기를 따로 구하고, 옵티마이저가 갱신할 때 **합쳐서** 반영 |

학습이 끝나면 W_in과 W_out 모두 단어 정보를 담지만, word2vec에서는 보통 **W_in만** 단어 벡터로 씁니다.

- W_in: 각 **행**이 단어 하나의 벡터 (V × H)
- W_out: 각 **열**이 단어 하나의 벡터 (H × V)

### 3-5 학습 데이터 준비

학습하려면 말뭉치를 **(맥락, 타깃) 쌍**으로 바꿔야 합니다. 과정은 세 단계입니다.

```mermaid
flowchart LR
    T["문장 텍스트"] -- "preprocess()" --> C["corpus<br/>단어 ID 배열"]
    C -- "create_contexts_target()" --> CT["contexts, target<br/>단어 ID"]
    CT -- "convert_one_hot()" --> OH["contexts (N×2×V)<br/>target (N×V)"]
```

**1단계: 단어 ID로 바꾸기** (`preprocess`, 2장에서 만든 함수)

```text
corpus = [0 1 2 3 4 1 5 6]
          you say goodbye and i say hello .
```

**2단계: 맥락과 타깃 만들기** (`create_contexts_target`)

양 끝 단어는 한쪽 맥락이 없으므로 타깃에서 빠집니다. 윈도우 크기 1이면 8개 단어에서 6개 쌍이 나옵니다.

| 번호 | 맥락 (ID) | 맥락 (단어) | 타깃 (ID) | 타깃 (단어) |
| --- | --- | --- | --- | --- |
| 0 | [0, 2] | you, goodbye | 1 | say |
| 1 | [1, 3] | say, and | 2 | goodbye |
| 2 | [2, 4] | goodbye, i | 3 | and |
| 3 | [3, 1] | and, say | 4 | i |
| 4 | [4, 5] | i, hello | 1 | say |
| 5 | [1, 6] | say, . | 5 | hello |

```python
def create_contexts_target(corpus, window_size=1):
    target = corpus[window_size:-window_size]   # 양 끝을 뺀 단어들
    contexts = []
    for idx in range(window_size, len(corpus) - window_size):
        cs = []
        for t in range(-window_size, window_size + 1):
            if t == 0:
                continue                         # 자기 자신(타깃)은 제외
            cs.append(corpus[idx + t])
        contexts.append(cs)
    return np.array(contexts), np.array(target)
```

**3단계: 원핫으로 바꾸기** (`convert_one_hot`)

| 배열 | 변환 전 shape | 변환 후 shape |
| --- | --- | --- |
| contexts | (6, 2) | (6, 2, 7) |
| target | (6,) | (6, 7) |

> **강의 포인트**: 학생들이 가장 헷갈려 하는 부분이 3차원 `contexts`입니다. "문장 6개 × 맥락 2개 × 어휘 7칸"이라고 읽어 주고, `contexts[:, 0]`이 "모든 샘플의 왼쪽 맥락"(6 × 7)이라는 것을 꼭 짚어 주세요.

### 3-6 SimpleCBOW 구현과 학습

[`simple_cbow.py`](../code/ch03/simple_cbow.py)는 3-3, 3-4의 구조를 클래스로 옮긴 것입니다. (원본 코드의 주석은 일본어입니다. 아래는 한국어로 다시 단 주석입니다.)

```python
class SimpleCBOW:
    def __init__(self, vocab_size, hidden_size):
        V, H = vocab_size, hidden_size

        # 가중치를 작은 무작위 값으로 초기화 (float32)
        W_in = 0.01 * np.random.randn(V, H).astype('f')
        W_out = 0.01 * np.random.randn(H, V).astype('f')

        # 계층 생성: 입력 측 MatMul 두 개가 W_in을 공유
        self.in_layer0 = MatMul(W_in)
        self.in_layer1 = MatMul(W_in)
        self.out_layer = MatMul(W_out)
        self.loss_layer = SoftmaxWithLoss()

        # 모든 가중치와 기울기를 리스트로 모음 (옵티마이저가 사용)
        layers = [self.in_layer0, self.in_layer1, self.out_layer]
        self.params, self.grads = [], []
        for layer in layers:
            self.params += layer.params
            self.grads += layer.grads

        # 학습 후 꺼내 쓸 단어 벡터 = W_in
        self.word_vecs = W_in

    def forward(self, contexts, target):
        h0 = self.in_layer0.forward(contexts[:, 0])   # 왼쪽 맥락
        h1 = self.in_layer1.forward(contexts[:, 1])   # 오른쪽 맥락
        h = (h0 + h1) * 0.5
        score = self.out_layer.forward(h)
        loss = self.loss_layer.forward(score, target)
        return loss

    def backward(self, dout=1):
        ds = self.loss_layer.backward(dout)
        da = self.out_layer.backward(ds)
        da *= 0.5                       # 평균 노드의 역전파
        self.in_layer1.backward(da)
        self.in_layer0.backward(da)
        return None
```

`self.params`에는 W_in이 **두 번** 들어갑니다(in_layer0, in_layer1). 1장의 `Trainer`는 갱신 전에 이런 중복 가중치를 찾아 기울기를 합쳐 주므로(`remove_duplicate`), 모델 쪽에서 따로 처리하지 않아도 됩니다.

[`train.py`](../code/ch03/train.py)는 데이터 준비부터 학습까지 한 번에 실행합니다.

```python
window_size = 1
hidden_size = 5
batch_size = 3
max_epoch = 1000

text = 'You say goodbye and I say hello.'
corpus, word_to_id, id_to_word = preprocess(text)

vocab_size = len(word_to_id)
contexts, target = create_contexts_target(corpus, window_size)
target = convert_one_hot(target, vocab_size)
contexts = convert_one_hot(contexts, vocab_size)

model = SimpleCBOW(vocab_size, hidden_size)
optimizer = Adam()
trainer = Trainer(model, optimizer)

trainer.fit(contexts, target, max_epoch, batch_size)
trainer.plot()                      # 손실 그래프

word_vecs = model.word_vecs         # 학습된 W_in
for word_id, word in id_to_word.items():
    print(word, word_vecs[word_id])
```

실행하면 손실이 에포크마다 줄어드는 그래프가 나오고, 마지막에 단어마다 5차원 벡터가 출력됩니다. 출력되는 숫자 자체는 실행할 때마다 다릅니다(무작위 초기화).

> **강의 포인트**: 문장 하나(단어 8개)로 학습했으므로 벡터에 의미가 제대로 담기지는 않습니다. "구조를 확인하는 실습"이라는 점을 분명히 하고, 큰 말뭉치(PTB)로 학습하려면 4장의 속도 개선이 필요하다고 다음 장으로 연결합니다.

### 3-7 확률로 다시 보는 CBOW

CBOW가 하는 일을 확률로 쓰면 "맥락 $w_{t-1}$, $w_{t+1}$이 주어졌을 때 가운데 단어가 $w_t$일 확률"을 구하는 것입니다.

$$
P(w_t \mid w_{t-1},\ w_{t+1})
$$

정답 단어의 확률이 클수록 좋으므로, 손실은 이 확률에 음의 로그를 씌운 값입니다. 교차 엔트로피 오차에서 정답 칸만 1인 원핫 벡터를 쓰면 정확히 이 식이 됩니다.

$$
L = -\log P(w_t \mid w_{t-1},\ w_{t+1})
$$

말뭉치 전체(길이 T)로 넓히면 각 위치의 손실을 평균 냅니다.

$$
L = -\frac{1}{T} \sum_{t=1}^{T} \log P(w_t \mid w_{t-1},\ w_{t+1})
$$

즉 CBOW 학습은 **이 손실을 최소화하는 W_in, W_out을 찾는 것**이고, 그 부산물로 W_in에 단어의 분산 표현이 생깁니다.

### 3-8 skip-gram 모델

**skip-gram**은 CBOW를 뒤집은 모델입니다. 가운데 단어 하나로 **양옆 맥락 단어들을 맞힙니다.**

```mermaid
flowchart LR
    subgraph CB["CBOW: 맥락 → 타깃"]
        a1["you"] --> m1(("say ?"))
        a2["goodbye"] --> m1
    end
    subgraph SG["skip-gram: 타깃 → 맥락"]
        m2["say"] --> b1(("you ?"))
        m2 --> b2(("goodbye ?"))
    end
```

구조로 보면 입력층이 1개, 출력층이 맥락 수만큼(윈도우 1이면 2개) 있습니다. 확률식과 손실은 다음과 같습니다. 맥락 단어들이 서로 독립이라고 가정하면 곱이 되고, 로그를 취하면 합이 됩니다.

$$
P(w_{t-1},\ w_{t+1} \mid w_t) = P(w_{t-1} \mid w_t)\,P(w_{t+1} \mid w_t)
$$

$$
L = -\frac{1}{T} \sum_{t=1}^{T} \left( \log P(w_{t-1} \mid w_t) + \log P(w_{t+1} \mid w_t) \right)
$$

출력층마다 손실을 구해 **더하는** 것이 CBOW(손실 1개)와의 차이입니다. 구현은 [`simple_skip_gram.py`](../code/ch03/simple_skip_gram.py)를 보면 됩니다.

| 비교 | CBOW | skip-gram |
| --- | --- | --- |
| 입력 → 출력 | 맥락 여러 개 → 타깃 1개 | 타깃 1개 → 맥락 여러 개 |
| 손실 개수 | 1개 | 맥락 수만큼 (합산) |
| 학습 속도 | 빠름 | 느림 (손실 계산이 맥락 수배) |
| 단어 벡터 품질 | 무난함 | 대체로 더 좋음, 특히 드물게 나오는 단어 |

문제를 더 어렵게 내는 쪽(skip-gram)이 더 좋은 표현을 배우는 경향이 있다고 설명하면 학생들이 이해하기 쉽습니다.

### 3-9 통계 기반과 추론 기반 비교

| 비교 | 통계 기반 (카운트 + SVD) | 추론 기반 (word2vec) |
| --- | --- | --- |
| 학습 방식 | 말뭉치 전체를 한 번에 | 미니배치로 반복 |
| 큰 말뭉치 | 행렬이 너무 커짐 | 데이터를 나눠 처리 가능 |
| 새 데이터 추가 | 처음부터 다시 계산 | 기존 가중치에서 이어서 학습 |
| 단어 유사도 | 잘 잡음 | 잘 잡음 |
| 유추 문제 (king − man + woman) | 상대적으로 약함 | 잘 푸는 경우가 많음 |

정리하면 "추론 기반이 무조건 우월하다"가 아니라, **유사도 성능은 비슷하고 확장성과 추가 학습에서 추론 기반이 유리**하다고 보면 됩니다. 실제로 skip-gram + 네거티브 샘플링이 동시발생 행렬을 특수하게 분해하는 것과 수학적으로 가깝다는 연구도 있어서, 두 방식은 생각보다 가까운 관계입니다. 통계와 추론을 합친 **GloVe** 같은 기법도 있습니다.

## 정리

- 통계 기반 기법은 V × V 행렬과 SVD 때문에 큰 말뭉치에 불리하다.
- 추론 기반 기법은 "주변 단어로 단어 맞히기"를 신경망이 학습하게 하고, 그 가중치를 단어 벡터로 쓴다.
- 원핫 벡터 × 가중치 행렬 = 가중치 행렬에서 행 하나 꺼내기.
- CBOW는 맥락 → 타깃, skip-gram은 타깃 → 맥락을 예측한다.
- 단어 벡터로는 보통 입력 측 가중치 W_in을 쓴다.
- 지금 구현은 어휘가 커지면 MatMul과 Softmax가 매우 느려진다 → **4장에서 Embedding 계층과 네거티브 샘플링으로 해결**.

## 실습 문제

**문제 1.** 문장 `I like deep learning and I like NLP.`에 대해 윈도우 크기 1로 `create_contexts_target`을 적용하면 맥락·타깃 쌍은 몇 개이고, `contexts`를 원핫으로 바꾼 뒤의 shape은 무엇인가요?

<details>
<summary>정답 보기</summary>

`preprocess` 결과 단어는 `i like deep learning and i like nlp .`로 9개, 어휘는 `i, like, deep, learning, and, nlp, .`로 7개입니다. 양 끝 1개씩을 빼므로 쌍은 9 − 2 = **7개**이고, 원핫 변환 후 `contexts`의 shape은 **(7, 2, 7)**입니다.

</details>

**문제 2.** `train.py`의 `window_size`를 2로 바꾸면 그대로 실행될까요? 실행되지 않는다면 `SimpleCBOW`의 어느 부분을 고쳐야 할까요?

<details>
<summary>정답 보기</summary>

`contexts`가 (N, 4, V)가 되지만 `SimpleCBOW`는 `contexts[:, 0]`, `contexts[:, 1]` 두 개만 사용합니다. 오류는 나지 않을 수 있지만 맥락 4개 중 2개만 쓰는 잘못된 모델이 됩니다. 맥락 수만큼 입력 MatMul 계층을 리스트로 만들고, 순전파에서는 모든 결과를 더해 맥락 수로 나누고, 역전파에서는 기울기에 `1 / 맥락 수`를 곱해 각 계층에 보내도록 고쳐야 합니다.

</details>

**문제 3.** `hidden_size`를 5에서 2로 바꿔 학습한 뒤, 2차원 단어 벡터를 matplotlib으로 산점도에 찍어 보세요. 2장 `count_method_small.py`의 SVD 결과 그림과 비교해 보고, 문장 하나로 학습한 결과를 해석할 때 주의할 점을 적어 보세요.

<details>
<summary>힌트</summary>

`word_vecs[:, 0]`, `word_vecs[:, 1]`을 x, y로 쓰고 `plt.annotate`로 단어를 표시합니다. 데이터가 문장 하나뿐이라 실행할 때마다 배치가 달라지며, 의미 있는 군집을 기대하기 어렵다는 점이 핵심입니다.

</details>

**문제 4.** CBOW와 skip-gram 중 어느 쪽이 학습이 더 오래 걸리는지, 그리고 그 이유를 손실 함수 식을 근거로 설명하세요.

<details>
<summary>정답 보기</summary>

skip-gram입니다. CBOW는 위치마다 손실 항이 1개지만, skip-gram은 맥락 단어 수만큼 손실 항이 있고 각각 V개 단어에 대한 Softmax를 계산해야 하므로 계산량이 맥락 수배로 늘어납니다.

</details>

## 예제 코드

| 파일 | 내용 |
| --- | --- |
| [cbow_predict.py](../code/ch03/cbow_predict.py) | CBOW 모델의 추론(순전파) 처리 |
| [simple_cbow.py](../code/ch03/simple_cbow.py) | 간단한 CBOW 모델 클래스 |
| [simple_skip_gram.py](../code/ch03/simple_skip_gram.py) | 간단한 skip-gram 모델 클래스 |
| [train.py](../code/ch03/train.py) | 작은 말뭉치로 CBOW 학습 |

## 실행 방법

```bash
cd code/ch03
python train.py
```

> 스크립트는 `common`, `dataset` 폴더를 상대 경로로 불러오므로 반드시 챕터 폴더 안에서 실행합니다.

## 챕터 이동

[◀ CHAPTER 2](CHAPTER%202%20%EC%9E%90%EC%97%B0%EC%96%B4%EC%99%80%20%EB%8B%A8%EC%96%B4%EC%9D%98%20%EB%B6%84%EC%82%B0%20%ED%91%9C%ED%98%84.md) | [전체 목차](../README.md) | [CHAPTER 4 ▶](CHAPTER%204%20word2vec%20%EC%86%8D%EB%8F%84%20%EA%B0%9C%EC%84%A0.md)
