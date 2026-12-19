# CHAPTER 7 RNN을 사용한 문장 생성

> 『밑바닥부터 시작하는 딥러닝 2』 CHAPTER 7 강의자료

## 목차

- [참고 자료](#참고-자료)
- [핵심 키워드](#핵심-키워드)
- [예제 코드](#예제-코드)
- [실행 방법](#실행-방법)
- [교안](#교안)
  - [7-1 문장 생성: 한 단어씩 뽑아 이어 붙이기](#7-1-문장-생성-한-단어씩-뽑아-이어-붙이기)
  - [7-2 seq2seq: 입력 시계열을 다른 시계열로 바꾸기](#7-2-seq2seq-입력-시계열을-다른-시계열로-바꾸기)
  - [7-3 장난감 문제: 덧셈으로 연습하기](#7-3-장난감-문제-덧셈으로-연습하기)
  - [7-4 가변 길이 맞추기: 패딩](#7-4-가변-길이-맞추기-패딩)
  - [7-5 Encoder: 문장을 하나의 벡터로](#7-5-encoder-문장을-하나의-벡터로)
  - [7-6 Decoder와 교사 강요(Teacher Forcing)](#7-6-decoder와-교사-강요teacher-forcing)
  - [7-7 seq2seq 개선 1: 입력 반전](#7-7-seq2seq-개선-1-입력-반전)
  - [7-8 seq2seq 개선 2: 엿보기 (Peeky)](#7-8-seq2seq-개선-2-엿보기-peeky)
  - [7-9 코드로 보기](#7-9-코드로-보기)
  - [정리](#정리)
  - [실습 문제](#실습-문제)
- [챕터 이동](#챕터-이동)

## 참고 자료

| 구분 | 링크 |
| --- | --- |
| 블로그 정리 (velog @cksgh0984) | [밑바닥부터 시작하는 딥러닝 2 Chapter 7. RNN을 사용한 문장 생성](https://velog.io/@cksgh0984/%EB%B0%91%EB%B0%94%EB%8B%A5%EB%B6%80%ED%84%B0-%EC%8B%9C%EC%9E%91%ED%95%98%EB%8A%94-%EB%94%A5%EB%9F%AC%EB%8B%9D-2-Chapter-7.-RNN%EC%9D%84-%EC%82%AC%EC%9A%A9%ED%95%9C-%EB%AC%B8%EC%9E%A5-%EC%83%9D%EC%84%B1) |
| 공식 예제 코드 (원본) | [ch07 - deep-learning-from-scratch-2](https://github.com/oreilly-japan/deep-learning-from-scratch-2/tree/master/ch07) |
| 예제 코드 (이 저장소) | [code/ch07](../code/ch07) |

## 핵심 키워드

- 언어 모델을 사용한 문장 생성
- 확률적 샘플링
- seq2seq (Encoder-Decoder)
- 시계열 데이터 변환용 장난감 문제(덧셈)
- 가변 길이 시계열과 패딩
- 입력 데이터 반전(Reverse)
- 엿보기(Peeky)
- seq2seq 응용 (기계 번역, 챗봇, 이미지 캡셔닝 등)

## 예제 코드

| 파일 | 내용 |
| --- | --- |
| [rnnlm_gen.py](../code/ch07/rnnlm_gen.py) | 문장 생성 기능을 추가한 RnnlmGen |
| [generate_text.py](../code/ch07/generate_text.py) | 학습된 Rnnlm으로 문장 생성 |
| [generate_better_text.py](../code/ch07/generate_better_text.py) | BetterRnnlm으로 문장 생성 |
| [show_addition_dataset.py](../code/ch07/show_addition_dataset.py) | 덧셈 데이터셋 살펴보기 |
| [seq2seq.py](../code/ch07/seq2seq.py) | Encoder · Decoder · Seq2seq 클래스 |
| [peeky_seq2seq.py](../code/ch07/peeky_seq2seq.py) | Peeky 디코더를 사용한 PeekySeq2seq |
| [train_seq2seq.py](../code/ch07/train_seq2seq.py) | 덧셈 데이터셋으로 seq2seq 학습 |

## 실행 방법

```bash
cd code/ch07
python train_seq2seq.py
```

> 스크립트는 `common`, `dataset` 폴더를 상대 경로로 불러오므로 반드시 챕터 폴더 안에서 실행합니다.

## 교안

### 7-1 문장 생성: 한 단어씩 뽑아 이어 붙이기

언어 모델은 다음 단어의 확률분포를 줍니다. 그 분포에서 단어를 하나 뽑고, 뽑은 단어를 다시 입력으로 넣으면 문장이 이어집니다.

```mermaid
flowchart LR
    S["시작 단어<br/>you"] --> M["언어 모델"]
    M --> P["다음 단어 확률분포"]
    P --> SM["단어 선택"]
    SM --> W["say 선택"]
    W -- "입력으로 다시 넣기" --> M
```

다음 단어를 고르는 방법은 두 가지입니다.

| 방식 | 선택 방법 | 특징 |
| --- | --- | --- |
| 가장 확률이 높은 단어 | 확률이 최대인 단어 하나 | 항상 같은 문장, 단조로움 |
| 확률대로 샘플링 | 확률에 비례해 무작위로 뽑음 | 매번 다른 문장, 다양하지만 가끔 어색함 |

예를 들어 `you` 다음 단어의 확률이 `say 0.6, goodbye 0.3, hello 0.1`이라고 해 봅시다. 가장 확률이 높은 방식은 항상 `say`를 고르고, 샘플링은 60%의 확률로 `say`를 고릅니다.

### 7-2 seq2seq: 입력 시계열을 다른 시계열로 바꾸기

기계 번역이나 질문 답하기처럼 **입력 문장을 다른 문장으로 바꾸는 문제**에는 seq2seq를 씁니다. 두 개의 RNN을 이어 붙인 구조입니다.

```mermaid
flowchart LR
    subgraph ENC["Encoder (읽기)"]
        direction LR
        E1["나는"] --> E2["고양이"] --> E3["이다"]
    end
    E3 -- "고정 길이 벡터 h" --> D1
    subgraph DEC["Decoder (말하기)"]
        direction LR
        D1["I"] --> D2["am"] --> D3["a cat"]
    end
```

| 구성 | 하는 일 | 출력 |
| --- | --- | --- |
| Encoder | 입력 문장 전체를 읽고 요약 | 마지막 은닉 상태 h (고정 길이) |
| Decoder | h를 시작 정보로 받아 한 단어씩 생성 | 출력 단어의 점수 |

### 7-3 장난감 문제: 덧셈으로 연습하기

실제 번역 데이터는 크고 복잡하므로, 이 장에서는 **문자열 덧셈**을 학습시킵니다. 입력은 식, 출력은 답입니다.

| 입력 | 정답 |
| --- | --- |
| `57+5` | `62` |
| `628+521` | `1149` |

입력과 출력의 길이가 서로 다르다는 점이 seq2seq 연습에 딱 맞습니다.

**입력을 뒤집으면 학습이 쉬워집니다.** `57+5`를 `5+75`로 뒤집으면 가까운 자리 숫자가 Encoder의 마지막 상태와 가깝게 놓이므로, 기울기가 잘 전달됩니다.

```mermaid
flowchart LR
    A["원래 입력<br/>5 7 + 5"] --> B["뒤집은 입력<br/>5 + 7 5"]
    B --> C["Encoder에 입력"]
```

### 7-4 가변 길이 맞추기: 패딩

미니배치로 학습하려면 한 묶음 안의 문장 길이가 같아야 합니다. 그래서 짧은 문장 뒤에 빈 칸(패딩)을 채웁니다. 여기서는 빈 칸을 `_`로 표시합니다.

| 원본 | 패딩 후 (길이 7) |
| --- | --- |
| `57+5` | `57+5___` |
| `628+521` | `628+521` |
| 정답 `62` | `62_____` |

> **강의 포인트**: 패딩은 "의미 없는 데이터로 길이를 맞춘다"는 것이고, 손실 계산에서 패딩 위치를 무시하는 처리도 함께 필요하다는 점을 짚어 주세요.

### 7-5 Encoder: 문장을 하나의 벡터로

Encoder는 LSTM으로 입력을 읽고, **마지막 시각의 은닉 상태**만 Decoder에 넘깁니다.

```mermaid
flowchart LR
    X1["5"] --> L1["LSTM"]
    X2["7"] --> L2["LSTM"]
    X3["+"] --> L3["LSTM"]
    L1 --> L2 --> L3 --> L4["…"]
    L4 --> H["마지막 은닉 상태 h<br/>(N × H)"]
```

| 항목 | shape |
| --- | --- |
| 전체 은닉 상태 hs | (N, T, H) |
| Decoder에 넘기는 h | (N, H) = hs의 마지막 시각 |

[`seq2seq.py`](../code/ch07/seq2seq.py)의 `Encoder.forward`는 `hs[:, -1, :]`만 반환합니다.

### 7-6 Decoder와 교사 강요(Teacher Forcing)

Decoder는 정답을 한 칸씩 밀어서 입력으로 씁니다. 이것을 **교사 강요**라고 합니다. 다음 단어를 맞히는 문제가 되도록 입력과 정답을 한 칸씩 어긋나게 만듭니다.

정답 시퀀스가 `6, 2, END`라면 다음과 같습니다.

| 시각 | Decoder 입력 | 정답 (맞혀야 할 단어) |
| --- | --- | --- |
| 1 | START | 6 |
| 2 | 6 | 2 |
| 3 | 2 | END |

```mermaid
flowchart LR
    T["정답 ts<br/>6 · 2 · END"] --> IN["입력 = ts 의 앞부분<br/>START · 6 · 2"]
    T --> OUT["정답 = ts 의 뒷부분<br/>6 · 2 · END"]
```

[`seq2seq.py`](../code/ch07/seq2seq.py)의 `Seq2seq.forward`는 `ts[:, :-1]`을 입력, `ts[:, 1:]`을 정답으로 나눕니다.

### 7-7 seq2seq 개선 1: 입력 반전

위 7-3에서 본 것처럼, 입력을 뒤집으면 번역이나 덧셈에서 가까운 단어 사이의 관계가 짧아져 학습이 빨라지고 정확도가 올라갑니다.

### 7-8 seq2seq 개선 2: 엿보기 (Peeky)

기본 seq2seq에서는 Encoder의 결과 h가 **첫 시각의 Decoder에만** 들어갑니다. Peeky는 h를 **모든 시각**의 Decoder 입력에 함께 넣어 줍니다.

```mermaid
flowchart TB
    H["Encoder 결과 h"] --> D1["Decoder 시각 1<br/>임베딩 + h"]
    H --> D2["Decoder 시각 2<br/>임베딩 + h"]
    H --> D3["Decoder 시각 3<br/>임베딩 + h"]
```

| 구분 | 기본 seq2seq | Peeky |
| --- | --- | --- |
| h가 들어가는 시각 | 첫 시각 | 모든 시각 |
| 입력 차원 | 임베딩 크기 | 임베딩 + h |

### 7-9 코드로 보기

| 파일 | 내용 |
| --- | --- |
| [`rnnlm_gen.py`](../code/ch07/rnnlm_gen.py) | 문장 생성 기능을 추가한 RnnlmGen |
| [`generate_text.py`](../code/ch07/generate_text.py) | 학습된 모델로 문장 생성 |
| [`generate_better_text.py`](../code/ch07/generate_better_text.py) | BetterRnnlm으로 문장 생성 |
| [`show_addition_dataset.py`](../code/ch07/show_addition_dataset.py) | 덧셈 데이터 예시 보기 |
| [`seq2seq.py`](../code/ch07/seq2seq.py) | Encoder, Decoder, Seq2seq 클래스 |
| [`peeky_seq2seq.py`](../code/ch07/peeky_seq2seq.py) | Peeky 방식 Seq2seq |
| [`train_seq2seq.py`](../code/ch07/train_seq2seq.py) | 덧셈 데이터로 학습 |

### 정리

- 문장 생성은 확률분포에서 단어를 뽑아 다시 입력으로 넣는 과정이다.
- seq2seq는 Encoder가 입력을 벡터로 요약하고 Decoder가 출력을 만든다.
- 미니배치 학습을 위해 패딩으로 길이를 맞춘다.
- 교사 강요는 정답을 한 칸 밀어 입력으로 쓴다.

### 실습 문제

**문제 1.** 같은 확률분포에서 가장 확률이 높은 단어만 고르는 방식과 샘플링 방식의 차이를 한 문장으로 설명해 보세요.

<details>
<summary>정답 보기</summary>

가장 확률이 높은 단어만 고르면 항상 같은 결과가 나오고, 샘플링은 확률에 따라 매번 다른 단어가 나올 수 있습니다.

</details>

**문제 2.** 정답 시퀀스가 `7, 1, END`일 때 Decoder의 입력과 정답을 각각 쓰세요.

<details>
<summary>정답 보기</summary>

입력은 **START, 7, 1**, 정답은 **7, 1, END**입니다.

</details>

**문제 3.** 입력 `12+3`을 뒤집으면 무엇이 되며, 왜 뒤집는 것이 도움이 되는지 설명해 보세요.

<details>
<summary>힌트</summary>

뒤집으면 `3+21`이 됩니다. 처음 읽는 숫자가 Decoder가 먼저 쓰는 답의 자리와 가까워진다는 점을 생각해 보세요.

</details>


## 챕터 이동

[◀ CHAPTER 6](CHAPTER%206%20%EA%B2%8C%EC%9D%B4%ED%8A%B8%EA%B0%80%20%EC%B6%94%EA%B0%80%EB%90%9C%20RNN.md) | [전체 목차](../README.md) | [CHAPTER 8 ▶](CHAPTER%208%20%EC%96%B4%ED%85%90%EC%85%98.md)
