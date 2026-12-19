# CHAPTER 6 게이트가 추가된 RNN

> 『밑바닥부터 시작하는 딥러닝 2』 CHAPTER 6 강의자료

## 목차

- [참고 자료](#참고-자료)
- [핵심 키워드](#핵심-키워드)
- [예제 코드](#예제-코드)
- [실행 방법](#실행-방법)
- [교안](#교안)
  - [6-1 RNN의 문제: 기억이 점점 흐려진다](#6-1-rnn의-문제-기억이-점점-흐려진다)
  - [6-2 기울기 폭발 대책: 기울기 클리핑](#6-2-기울기-폭발-대책-기울기-클리핑)
  - [6-3 LSTM: 기억 셀이라는 고속도로](#6-3-lstm-기억-셀이라는-고속도로)
  - [6-4 왜 LSTM에서는 기울기가 덜 사라질까](#6-4-왜-lstm에서는-기울기가-덜-사라질까)
  - [6-5 GRU: 더 단순한 게이트 구조](#6-5-gru-더-단순한-게이트-구조)
  - [6-6 RNNLM 개선 1: 다층 LSTM과 드롭아웃](#6-6-rnnlm-개선-1-다층-lstm과-드롭아웃)
  - [6-7 RNNLM 개선 2: 가중치 공유](#6-7-rnnlm-개선-2-가중치-공유)
  - [6-8 코드로 보기](#6-8-코드로-보기)
  - [정리](#정리)
  - [실습 문제](#실습-문제)
- [챕터 이동](#챕터-이동)

## 참고 자료

| 구분 | 링크 |
| --- | --- |
| 블로그 정리 (velog @cksgh0984) | [밑바닥부터 시작하는 딥러닝 2. Chapter 6. 게이트가 추가된 RNN](https://velog.io/@cksgh0984/%EB%B0%91%EB%B0%94%EB%8B%A5%EB%B6%80%ED%84%B0-%EC%8B%9C%EC%9E%91%ED%95%98%EB%8A%94-%EB%94%A5%EB%9F%AC%EB%8B%9D-2.-Chapter-6.-%EA%B2%8C%EC%9D%B4%ED%8A%B8%EA%B0%80-%EC%B6%94%EA%B0%80%EB%90%9C-RNN) |
| 공식 예제 코드 (원본) | [ch06 - deep-learning-from-scratch-2](https://github.com/oreilly-japan/deep-learning-from-scratch-2/tree/master/ch06) |
| 예제 코드 (이 저장소) | [code/ch06](../code/ch06) |

## 핵심 키워드

- 기울기 소실과 기울기 폭발
- 기울기 클리핑
- LSTM과 기억 셀
- output · forget · input 게이트
- LSTM 계층과 TimeLSTM 계층
- LSTM 계층 다층화
- 드롭아웃(변형 드롭아웃)
- 가중치 공유
- GRU

## 예제 코드

| 파일 | 내용 |
| --- | --- |
| [rnn_gradient_graph.py](../code/ch06/rnn_gradient_graph.py) | RNN 역전파에서 기울기 크기 변화 관찰 |
| [clip_grads.py](../code/ch06/clip_grads.py) | 기울기 클리핑 구현 |
| [rnnlm.py](../code/ch06/rnnlm.py) | LSTM을 사용한 언어 모델(Rnnlm) |
| [train_rnnlm.py](../code/ch06/train_rnnlm.py) | Rnnlm 학습 |
| [better_rnnlm.py](../code/ch06/better_rnnlm.py) | 다층화·드롭아웃·가중치 공유를 적용한 BetterRnnlm |
| [train_better_rnnlm.py](../code/ch06/train_better_rnnlm.py) | BetterRnnlm 학습 (GPU 권장) |
| [eval.py](../code/ch06/eval.py) | 학습된 모델의 퍼플렉서티 평가 |
| [Rnnlm.pkl](../code/ch06/Rnnlm.pkl) | 학습된 Rnnlm 가중치 |

## 실행 방법

```bash
cd code/ch06
python train_rnnlm.py
```

> 스크립트는 `common`, `dataset` 폴더를 상대 경로로 불러오므로 반드시 챕터 폴더 안에서 실행합니다.

## 교안

### 6-1 RNN의 문제: 기억이 점점 흐려진다

RNN은 과거를 기억할 수 있지만, 멀리 떨어진 정보는 잘 전달되지 않습니다. 원인은 역전파 때 기울기가 시각마다 여러 번 곱해진다는 데 있습니다.

```mermaid
flowchart LR
    G0["기울기 1.0"] -- "× 0.9" --> G1["0.9"]
    G1 -- "× 0.9" --> G2["0.81"]
    G2 -- "× 0.9 …" --> G3["10 시각 뒤<br/>0.9¹⁰ ≈ 0.35"]
```

같은 값을 여러 번 곱하면 결과가 어떻게 변하는지 보겠습니다.

| 시각마다 곱하는 값 | 10번 곱한 결과 | 50번 곱한 결과 | 현상 |
| --- | --- | --- | --- |
| 0.9 | 약 0.35 | 약 0.005 | **기울기 소실** |
| 1.1 | 약 2.59 | 약 117 | **기울기 폭발** |

RNN에서 기울기가 0.9 근처에 있으면 지워지고, 1.1 근처에 있으면 폭발합니다.

> **강의 포인트**: 예시로 "Tom ... ?" 문장을 보여 주세요. 빈칸을 맞히려면 문장 앞의 Tom을 기억해야 하는데, 그 정보의 기울기가 소실되면 학습이 되지 않습니다.

### 6-2 기울기 폭발 대책: 기울기 클리핑

기울기 폭발은 기울기의 크기를 잘라서 막습니다. 기울기 전체 크기(노름)가 기준값을 넘으면 방향은 그대로 두고 크기만 줄입니다.

$$
\text{if } \lVert g \rVert > \theta:\quad g \leftarrow g \cdot \frac{\theta}{\lVert g \rVert}
$$

| 항목 | 값 |
| --- | --- |
| 기준값 θ | 5 |
| 기울기 크기 ‖g‖ | 10 |
| 적용 비율 | 5 / 10 = 0.5 |
| 결과 | 기울기 크기가 10 → 5, 방향은 그대로 |

```mermaid
flowchart LR
    G["기울기 g"] --> N{"‖g‖ > θ ?"}
    N -- "아니오" --> K["그대로 사용"]
    N -- "예" --> S["크기를 θ로 맞춤<br/>방향은 그대로"]
```

### 6-3 LSTM: 기억 셀이라는 고속도로

LSTM은 기억을 따로 저장하는 **기억 셀 c**를 두고, 세 개의 **게이트**로 무엇을 지우고, 무엇을 쓰고, 무엇을 내보낼지 조절합니다.

```mermaid
flowchart LR
    CP["기억 셀 c(t-1)"] --> MF["× 곱셈"]
    FG["forget 게이트 f<br/>(sigmoid)"] --> MF
    MF --> AD["+ 덧셈"]
    NG["새 정보 g<br/>(tanh)"] --> MI["× 곱셈"]
    IG["input 게이트 i<br/>(sigmoid)"] --> MI
    MI --> AD
    AD --> CT["기억 셀 c(t)"]
    CT --> TH["tanh"]
    OG["output 게이트 o<br/>(sigmoid)"] --> MO["× 곱셈"]
    TH --> MO
    MO --> HT["은닉 상태 h(t)"]
```

수식으로 정리하면 다음과 같습니다. $\odot$은 원소별 곱입니다.

$$
\begin{aligned}
f_t &= \sigma(\cdots), \quad i_t = \sigma(\cdots), \quad o_t = \sigma(\cdots), \quad g_t = \tanh(\cdots) \\
c_t &= f_t \odot c_{t-1} + i_t \odot g_t \\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}
$$

| 게이트 | 값의 범위 | 역할 | 비유 |
| --- | --- | --- | --- |
| forget f | 0 ~ 1 | 이전 기억을 얼마나 남길지 | 지우개 |
| input i | 0 ~ 1 | 새 정보를 얼마나 쓸지 | 기록 밸브 |
| 후보 g | −1 ~ 1 | 새로 쓸 내용 | 새 메모 |
| output o | 0 ~ 1 | 기억 중 얼마나 밖으로 보낼지 | 출력 밸브 |

> **강의 포인트**: 게이트 값이 1에 가까우면 "통과", 0에 가까우면 "차단"이라는 한 문장으로 정리해 주세요.

### 6-4 왜 LSTM에서는 기울기가 덜 사라질까

기억 셀의 경로만 떼어 보면 다음 식이 전부입니다.

$$
c_t = f_t \odot c_{t-1} + (\text{새 정보})
$$

기억 셀을 따라 거꾸로 전달되는 기울기는 **원소별 곱 $f_t$**만 거칩니다. 시각마다 가중치 행렬을 곱하고 tanh를 씌우던 RNN과 달리, 게이트 값이 1 근처에 있으면 기울기가 거의 줄지 않고 흐릅니다.

| 비교 | RNN | LSTM (기억 셀 경로) |
| --- | --- | --- |
| 시각마다 하는 연산 | 행렬 곱 + tanh | 원소별 곱 (× f) |
| 기울기 변화 | 매번 크기가 바뀜 | f가 1 근처면 거의 그대로 |
| 장기 의존성 | 학습이 어려움 | 상대적으로 잘 학습됨 |

### 6-5 GRU: 더 단순한 게이트 구조

GRU는 기억 셀을 따로 두지 않고, 게이트를 두 개만 씁니다. 구조가 단순해서 계산이 가볍습니다.

| 구분 | LSTM | GRU |
| --- | --- | --- |
| 상태 | 은닉 상태 h + 기억 셀 c | 은닉 상태 h |
| 게이트 | forget, input, output (3개) | update, reset (2개) |
| 계산량 | 상대적으로 많음 | 상대적으로 적음 |

### 6-6 RNNLM 개선 1: 다층 LSTM과 드롭아웃

LSTM 층을 여러 겹 쌓으면 더 복잡한 관계를 배울 수 있지만, 데이터에 과하게 맞는 **과적합**이 생기기 쉽습니다. 이때 드롭아웃을 씁니다.

```mermaid
flowchart TB
    subgraph T["시각 t"]
        direction TB
        EM["Embedding"] --> L1["LSTM 층 1"]
        L1 --> D1["Dropout"]
        D1 --> L2["LSTM 층 2"]
        L2 --> D2["Dropout"]
        D2 --> AF["Affine"]
    end
```

드롭아웃은 **층과 층 사이(세로 방향)**에만 넣습니다. 시각과 시각 사이(가로 방향)에 넣으면 기억 셀이 전달하던 정보가 끊기기 때문입니다.

### 6-7 RNNLM 개선 2: 가중치 공유

입력 쪽 Embedding의 가중치는 (V × H), 출력 쪽 Affine의 가중치는 (H × V)입니다. 둘은 전치 관계이므로, 같은 행렬을 함께 쓸 수 있습니다.

```mermaid
flowchart LR
    W["가중치 W (V × H)"] --> E["Embedding<br/>행 꺼내기"]
    W -- "전치 Wᵀ" --> A["Affine<br/>점수 계산"]
```

| 항목 | 공유 전 | 공유 후 |
| --- | --- | --- |
| 가중치 개수 | 2 · V · H | V · H |
| 조건 | 없음 | 임베딩 차원 D = 은닉 차원 H |

파라미터가 절반으로 줄어 과적합이 줄고, 정확도도 좋아지는 경우가 많습니다.

### 6-8 코드로 보기

| 파일 | 내용 |
| --- | --- |
| [`rnn_gradient_graph.py`](../code/ch06/rnn_gradient_graph.py) | 시각이 길어질 때 기울기 크기 변화 그래프 |
| [`clip_grads.py`](../code/ch06/clip_grads.py) | 기울기 클리핑 구현 |
| [`rnnlm.py`](../code/ch06/rnnlm.py) | LSTM 기반 Rnnlm |
| [`train_rnnlm.py`](../code/ch06/train_rnnlm.py) | 클리핑을 적용해 학습 |
| [`better_rnnlm.py`](../code/ch06/better_rnnlm.py) | 다층 LSTM, 드롭아웃, 가중치 공유를 적용한 BetterRnnlm |
| [`train_better_rnnlm.py`](../code/ch06/train_better_rnnlm.py) | BetterRnnlm 학습 (GPU 권장) |
| [`eval.py`](../code/ch06/eval.py) | 저장된 모델의 퍼플렉서티 평가 |

### 정리

- 기울기 소실과 폭발은 같은 값을 여러 번 곱하면서 생긴다.
- 기울기 클리핑은 폭발을 막는다.
- LSTM은 원소별 곱으로만 흐르는 기억 셀로 장기 기억을 돕는다.
- 다층 LSTM, 드롭아웃, 가중치 공유로 언어 모델을 개선한다.

### 실습 문제

**문제 1.** 매 시각 기울기에 0.8을 곱한다면 20시각 뒤의 기울기는 약 얼마인가요?

<details>
<summary>정답 보기</summary>

0.8²⁰ ≈ **0.0115**입니다. 처음 기울기의 1%보다 작아집니다.

</details>

**문제 2.** 기억 셀 경로에서 기울기가 잘 흐르는 이유를 한 문장으로 설명해 보세요.

<details>
<summary>정답 보기</summary>

기억 셀 경로에는 행렬 곱과 tanh 없이 원소별 곱(f)만 있어서, forget 게이트 값이 1 근처일 때 기울기가 거의 줄지 않기 때문입니다.

</details>

**문제 3.** 드롭아웃을 가로 방향(시각 사이)에 넣지 않는 이유는 무엇인가요?

<details>
<summary>힌트</summary>

기억 셀이 시각을 건너 전달하는 정보가 드롭아웃으로 무작위로 끊기기 때문입니다.

</details>


## 챕터 이동

[◀ CHAPTER 5](CHAPTER%205%20%EC%88%9C%ED%99%98%20%EC%8B%A0%EA%B2%BD%EB%A7%9D%28RNN%29.md) | [전체 목차](../README.md) | [CHAPTER 7 ▶](CHAPTER%207%20RNN%EC%9D%84%20%EC%82%AC%EC%9A%A9%ED%95%9C%20%EB%AC%B8%EC%9E%A5%20%EC%83%9D%EC%84%B1.md)
