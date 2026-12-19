# 밑바닥부터 시작하는 딥러닝 2 강의자료

『밑바닥부터 시작하는 딥러닝 2』(사이토 고키 지음, 한빛미디어)를 교재로 사용하는 강의자료 저장소입니다.

## 목차

- [챕터 구성](#챕터-구성)
- [폴더 구조](#폴더-구조)
- [실습 환경](#실습-환경)
- [저작권 및 라이선스](#저작권-및-라이선스)

## 챕터 구성

| 장 | 제목 | 블로그 정리 | 예제 코드 |
| --- | --- | --- | --- |
| 1 | [신경망 복습](chapters/CHAPTER%201%20%EC%8B%A0%EA%B2%BD%EB%A7%9D%20%EB%B3%B5%EC%8A%B5.md) | [velog](https://velog.io/@cksgh0984/%EB%B0%91%EB%B0%94%EB%8B%A5%EB%B6%80%ED%84%B0-%EC%8B%9C%EC%9E%91%ED%95%98%EB%8A%94-%EB%94%A5%EB%9F%AC%EB%8B%9D-2-Chapter-1.-%EC%8B%A0%EA%B2%BD%EB%A7%9D-%EB%B3%B5%EC%8A%B5) | [code/ch01](code/ch01) |
| 2 | [자연어와 단어의 분산 표현](chapters/CHAPTER%202%20%EC%9E%90%EC%97%B0%EC%96%B4%EC%99%80%20%EB%8B%A8%EC%96%B4%EC%9D%98%20%EB%B6%84%EC%82%B0%20%ED%91%9C%ED%98%84.md) | [velog](https://velog.io/@cksgh0984/%EB%B0%91%EB%B0%94%EB%8B%A5%EB%B6%80%ED%84%B0-%EC%8B%9C%EC%9E%91%ED%95%98%EB%8A%94-%EB%94%A5%EB%9F%AC%EB%8B%9D-2-Chapter-2.-%EC%9E%90%EC%97%B0%EC%96%B4%EC%99%80-%EB%8B%A8%EC%96%B4%EC%9D%98-%EB%B6%84%EC%82%B0-%ED%91%9C%ED%98%84) | [code/ch02](code/ch02) |
| 3 | [word2vec](chapters/CHAPTER%203%20word2vec.md) | [velog](https://velog.io/@cksgh0984/%EB%B0%91%EB%B0%94%EB%8B%A5%EB%B6%80%ED%84%B0-%EC%8B%9C%EC%9E%91%ED%95%98%EB%8A%94-%EB%94%A5%EB%9F%AC%EB%8B%9D-2-Chapter-3.-word2vec) | [code/ch03](code/ch03) |
| 4 | [word2vec 속도 개선](chapters/CHAPTER%204%20word2vec%20%EC%86%8D%EB%8F%84%20%EA%B0%9C%EC%84%A0.md) | [velog](https://velog.io/@cksgh0984/%EB%B0%91%EB%B0%94%EB%8B%A5%EB%B6%80%ED%84%B0-%EC%8B%9C%EC%9E%91%ED%95%98%EB%8A%94-%EB%94%A5%EB%9F%AC%EB%8B%9D-2.-Chapter-4.-word2vec-%EC%86%8D%EB%8F%84-%EA%B0%9C%EC%84%A0) | [code/ch04](code/ch04) |
| 5 | [순환 신경망(RNN)](chapters/CHAPTER%205%20%EC%88%9C%ED%99%98%20%EC%8B%A0%EA%B2%BD%EB%A7%9D%28RNN%29.md) | [velog](https://velog.io/@cksgh0984/%EB%B0%91%EB%B0%94%EB%8B%A5%EB%B6%80%ED%84%B0-%EC%8B%9C%EC%9E%91%ED%95%98%EB%8A%94-%EB%94%A5%EB%9F%AC%EB%8B%9D-2-Chapter-5.-RNN) | [code/ch05](code/ch05) |
| 6 | [게이트가 추가된 RNN](chapters/CHAPTER%206%20%EA%B2%8C%EC%9D%B4%ED%8A%B8%EA%B0%80%20%EC%B6%94%EA%B0%80%EB%90%9C%20RNN.md) | [velog](https://velog.io/@cksgh0984/%EB%B0%91%EB%B0%94%EB%8B%A5%EB%B6%80%ED%84%B0-%EC%8B%9C%EC%9E%91%ED%95%98%EB%8A%94-%EB%94%A5%EB%9F%AC%EB%8B%9D-2.-Chapter-6.-%EA%B2%8C%EC%9D%B4%ED%8A%B8%EA%B0%80-%EC%B6%94%EA%B0%80%EB%90%9C-RNN) | [code/ch06](code/ch06) |
| 7 | [RNN을 사용한 문장 생성](chapters/CHAPTER%207%20RNN%EC%9D%84%20%EC%82%AC%EC%9A%A9%ED%95%9C%20%EB%AC%B8%EC%9E%A5%20%EC%83%9D%EC%84%B1.md) | [velog](https://velog.io/@cksgh0984/%EB%B0%91%EB%B0%94%EB%8B%A5%EB%B6%80%ED%84%B0-%EC%8B%9C%EC%9E%91%ED%95%98%EB%8A%94-%EB%94%A5%EB%9F%AC%EB%8B%9D-2-Chapter-7.-RNN%EC%9D%84-%EC%82%AC%EC%9A%A9%ED%95%9C-%EB%AC%B8%EC%9E%A5-%EC%83%9D%EC%84%B1) | [code/ch07](code/ch07) |
| 8 | [어텐션](chapters/CHAPTER%208%20%EC%96%B4%ED%85%90%EC%85%98.md) | [velog](https://velog.io/@cksgh0984/%EB%B0%91%EB%B0%94%EB%8B%A5%EB%B6%80%ED%84%B0-%EC%8B%9C%EC%9E%91%ED%95%98%EB%8A%94-%EB%94%A5%EB%9F%AC%EB%8B%9D-2.-Chapter-8.-%EC%96%B4%ED%85%90%EC%85%98) | [code/ch08](code/ch08) |

## 폴더 구조

```text
dl-from-scratch-2-lecture/
├── README.md
├── requirements.txt
├── chapters/          # 챕터별 강의자료 (CHAPTER 1 ~ 8)
└── code/              # 공식 예제 코드 (MIT License)
    ├── ch01 ~ ch08/
    ├── common/
    └── dataset/
```

## 실습 환경

- Python 3.8 이상
- NumPy, Matplotlib
- (선택) CuPy: GPU로 학습할 때 사용

```bash
pip install -r requirements.txt
cd code/ch01
python train.py
```

## 저작권 및 라이선스

- `code/` 폴더: 공식 저장소 [oreilly-japan/deep-learning-from-scratch-2](https://github.com/oreilly-japan/deep-learning-from-scratch-2)의 코드이며 MIT License를 따릅니다. (Copyright (c) 2018 Koki Saitoh, [code/LICENSE.md](code/LICENSE.md))
- 블로그 정리 글은 링크만 제공하며, 본문은 이 저장소에 포함하지 않습니다.
- 교재 내용의 저작권은 저자와 출판사에 있습니다.
