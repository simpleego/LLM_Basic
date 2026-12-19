# 예제 코드

이 폴더의 코드는 『밑바닥부터 시작하는 딥러닝 2』 공식 저장소
[oreilly-japan/deep-learning-from-scratch-2](https://github.com/oreilly-japan/deep-learning-from-scratch-2)의 코드를 그대로 가져온 것입니다.

- 저작권: Copyright (c) 2018 Koki Saitoh
- 라이선스: MIT License ([LICENSE.md](LICENSE.md))

## 폴더 구성

| 폴더 | 내용 |
| --- | --- |
| [ch01](ch01) | CHAPTER 1 신경망 복습 |
| [ch02](ch02) | CHAPTER 2 자연어와 단어의 분산 표현 |
| [ch03](ch03) | CHAPTER 3 word2vec |
| [ch04](ch04) | CHAPTER 4 word2vec 속도 개선 |
| [ch05](ch05) | CHAPTER 5 순환 신경망(RNN) |
| [ch06](ch06) | CHAPTER 6 게이트가 추가된 RNN |
| [ch07](ch07) | CHAPTER 7 RNN을 사용한 문장 생성 |
| [ch08](ch08) | CHAPTER 8 어텐션 |
| [common](common) | 여러 챕터에서 함께 쓰는 계층 · 함수 · 옵티마이저 · Trainer |
| [dataset](dataset) | 스파이럴 · PTB · 덧셈 · 날짜 데이터셋 로더 |

## 실행 방법

각 스크립트는 `sys.path.append('..')`로 `common`, `dataset`을 불러오므로 **챕터 폴더 안에서** 실행합니다.

```bash
cd code/ch01
python train.py
```

PTB 데이터셋은 처음 실행할 때 `dataset` 폴더에 자동으로 내려받습니다.
GPU(CuPy)를 쓰려면 `common/config.py`에서 `GPU = True`로 바꿉니다.
