# CHAPTER 0 LLM이 만들어지기까지
- 0.1 구성 요소
  - 언어 모델의 원리  
    - 언어 모델이란 주어진 문자열이 ‘얼마나 자연스럽고 적절한지’를 확률로 나타내는 모델입니다.  
      - 다음 두 문장을 생각해 봅시다.

        > A cat sat on the mat  
        > Mat the on sat cat a

        언어 모델은 첫 번째 문장에 더 높은 확률을 부여합니다.
        
        <img width="70%"  alt="image" src="https://github.com/user-attachments/assets/a3a81f2f-d674-405a-a67c-40d56ced71fa" />
        
        ---
        
        - 언어모델의 특징은 **텍스트 데이터만으로 학습할 수 있다.** --> **자기지도학습**
        - **자기 지도 학습(Self-Supervised Learning, SSL)** 은 사람이 붙인 정답(레이블) 없이 데이터 자체에서 의사 레이블(기준값)을 만들어 모델을 학습시키는 머신러닝 기법이다.
        - 지도 학습의 높은 라벨링 비용·편향 문제를 줄이면서도, 비지도 학습보다 목적 있는 표현(representation)을 뽑아낼 수 있어 거대 AI 모델의 사전 학습 표준으로 쓰인다.
         
        **표- 1 입력으로부터 자동 생성되는 정답 레이블**
        | 입력 | 정답 레이블 |
        | --- | --- |
        | A | cat |
        | A cat | sat |
        | A cat sat | on |
        | A cat sat on | the |
        | A cat sat on the | mat |

  - 토큰화  
    사람이 쓰는 문장을 모델이 계산할 수 있도록 작은 조각(토큰)으로 나누고, 각 조각을 고유한 정수 ID로 바꾸는 전처리 과정입니다. 현대 LLM은 대부분 자주 쓰이는 표현은 통째로, 희귀한 표현은 조각으로 나누는 서브워드(Subword) 기반 토큰화를 표준으로 씁니다.
   
    - 대표적인 토큰화 방법   
      -  단어 기반 (Word-based)
      -   문자 기반 (Character-based)
      -   바이트 기반 (Byte-level)
      -  **BPE (Byte Pair Encoding)** : 현대 LLM이 주로 사용하는 기법
      -   Byte-level BPE
      -  WordPiece
      -  Unigram
      -  SentencePiece
      -  형태소 기반 (Morpheme-based)
      ---  
      -  "A cat sat on the mat" → ["A", "cat", "sat", "on", "the", "mat"]
      ---
   
    - BPE를 이용한 토큰화 예제
   
       <img width="70%" alt="image" src="https://github.com/user-attachments/assets/03b6c793-2a3f-44f6-a9df-9513f0df426e" />
   
      
- 트랜스포머

     <img width="70%" alt="image" src="https://github.com/user-attachments/assets/8a634660-5deb-4329-b95b-02e67e44ce4c" />

   ---

    <img width="70%"  alt="image" src="https://github.com/user-attachments/assets/2a2416a6-74ab-4359-8a45-a0605d19cb6e" />

  ---  

  - [GPT시리즈](https://github.com/simpleego/LLM_Basic/blob/main/GPT%EC%8B%9C%EB%A6%AC%EC%A6%88.md)

---
  - <img width="70%"  alt="image" src="https://github.com/user-attachments/assets/dee29484-e6f0-4aba-b542-22fba2fc2207" />

- 0.2 LLM의 사전 학습
  - LLM의 학습 과정은 크게 사전 학습과 사후 학습의 두 단계로 나뉩니다.  
  - 두 과정을 거치며 LLM은 우리가 일상에서 이용하는 똑똑한 AI로 성장합니다.  
  - 사전 학습은 대량의 텍스트를 읽으며 언어의 쓰임과 일반적인 지식을 익히는 과정입니다. 사람의 학습에 비유하면, 많은 책을 읽으며 언어 능력과 기초 지식을 쌓는 단계에 해당합니다.

  ### 데이터 수집과 전처리

- 사전 학습에는 주로 인터넷에서 수집한 텍스트 데이터를 사용합니다. 뉴스 기사, 전자책, 논문, 위키백과, 코드 저장소 등 다양한 출처에서 데이터를 모읍니다. 또한 2024년경부터는 다양한 LLM이 생성한 합성 데이터를 학습에 사용하는 사례도 늘고 있습니다.

- 데이터를 수집하는 방법은 크게 두 가지입니다. 하나는 직접 웹을 크롤링하는 것이고, 다른 하나는 Common Crawl과 같은 단체가 공개한 데이터셋을 이용하는 방법입니다.

- 인터넷에서 수집한 텍스트 데이터는 품질을 높이고 위험을 줄이기 위해 여러 단계의 정제 과정을 거칩니다. 예를 들어 연구용으로 공개된 FineWeb 데이터셋<sup>[Penedo et al., 2024]</sup>은 [그림 0-6]과 같은 과정을 차례로 거쳐 만들어집니다.


- FineWeb 데이터셋의 전처리 파이프라인
<img width="70%"  alt="image" src="https://github.com/user-attachments/assets/fea2090e-0408-46e8-aafc-ba1dfddb7789" />


- 0.3 LLM의 사후 학습

---

# [PART I 기본편: CodeBot 만들기]
- I.1 개발 흐름
- I.2 사전 학습
- I.3 SFT(지도 파인튜닝)
- I.4 강화 학습

## CHAPTER 1 토크나이저 (기본편)
- 1.1 문자 단위 토큰화
- 1.2 바이트 단위 토큰화
- 1.3 BPE의 학습 알고리즘
- 1.4 BPE를 적용한 인코딩과 디코딩
- 1.5 특수 토큰 대응
- 1.6 사전 토큰화
- 1.7 TinyCodes를 이용한 학습
- 1.8 토크나이저 평가
- 1.9 TinyCodes 인코딩
- 1.10 정리

## CHAPTER 2 모델 (기본편)
- 2.1 어텐션 기본 원리
- 2.2 어텐션의 수식과 구현
- 2.3 어텐션 스케일링
- 2.4 트랜스포머 기본 구조
- 2.5 위치 인코딩
- 2.6 어텐션 마스크
- 2.7 밸류 변환 행렬 효율 개선
- 2.8 멀티헤드 어텐션
- 2.9 트랜스포머 블록
- 2.10 GPT-2
- 2.11 정리

## CHAPTER 3 학습 (기본편)
- 3.1 사전 학습
- 3.2 텍스트 생성
- 3.3 SFT(지도 파인튜닝)
- 3.4 SFT 모델과 나누는 대화
- 3.5 강화 학습과 언어 모델
- 3.6 정책 경사법
- 3.7 베이스라인
- 3.8 오프-정책과 클리핑
- 3.9 GRPO
- 3.10 정리
