# GPT 시리즈

2026년 12월 현재 OpenAI의 GPT 시리즈는 초기 언어 모델(GPT-1~3)과 멀티모달·추론 전환기(GPT-4·o 시리즈, GPT-5 시리즈)를 거쳐 최신 플래그십인 GPT-6.3 Astra까지 발전했습니다.   
[1] (https://openai.com/index/gpt-6-astra/)   
[2] (https://help.openai.com/en/articles/9624314-model-release-notes)  
[3] (https://blog.naver.com/design_anab/223843692443)  

현재 라인업은 과거의 mini, nano 접미사 대신 체급별로 Astra(최상위) · Sol(주력) · Terra(균형) · Luna(경량) 명칭을 사용하는 것이 특징입니다.   
[1] (https://developers.openai.com/api/docs/models/all)   
[2] (https://www.gpters.org/news/post/gpt-5-6-congjeongri-sol-terra-luna-caiwa-gagyeog-geurigo-culsiil)

1. 세대별 주요 발전 흐름 

- 세대	출시 시기	대표 모델	핵심 특징 및 의의
- 초기 모델	2018 ~ 2020	GPT-1, GPT-2, GPT-3	트랜스포머 기반 자기회귀 생성 및 대규모 파라미터 확장(Few-shot 학습 확립)
- 대화형 대중화	2022.11	GPT-3.5	RLHF(인간 피드백 강화학습) 적용, ChatGPT 출시로 생성형 AI 대중화 시작
- 멀티모달 시대	2023 ~ 2025	GPT-4, GPT-4o, GPT-4.5, GPT-4.1	이미지·음성 네이티브 통합(4o), 감성·창의성 강화(4.5), 100만 토큰 문맥 및 코딩 특화(4.1)
- 추론 특화(별도 트랙)	2024 ~ 2025	o1, o3, o4-mini	답변 전 사고 사슬(CoT)을 길게 거쳐 수학·과학·코딩의 논리적 추론 극대화
- 추론·에이전트 통합	2025.08 ~ 2026.07	GPT-5 ~ GPT-5.6	일반 대화와 추론(Thinking) 모델 통합, 자율 에이전트 기능 및 1.05M 컨텍스트 확대
- 현행 세대 (최신)	2026.09 ~ 2026.12	GPT-6 ~ GPT-6.3	최상위 Astra 등급 신설, 영상의 움직임·소리 직접 인지 및 24시간 이상 연속 작업(Persistent Mode) 지원

1. 세대별 주요 발전 흐름스프레드시트로 내보내기 

2. 현재 주력 라인업 (2026년 12월 기준) 

OpenAI API 공식 모델 문서 기준으로 현재 플래그십은 체급에 따라 4가지 모델로 나뉘며, 모두 최대 105만(1.05M) 토큰 컨텍스트와 128K 최대 출력을 지원합니다. [1] (https://developers.openai.com/api/docs/models)
• GPT-6.3 Astra (gpt-6.3-astra): 2026년 12월 11일 공개된 현존 최고 성능 플래그십 모델입니다. 별도 자막이나 정지 프레임 없이 영상의 움직임과 소리를 직접 이해하며, Codex 및 Responses API에서 24시간 이상 단일 과제를 지속 수행(Persistent Mode)할 수 있습니다.
• GPT-6.2 Sol (gpt-6.2-sol): 일상적인 고난도 업무, 소프트웨어 개발, 에이전트 실행에 최적화된 표준 주력 모델입니다.
• GPT-6.1 Terra (gpt-6.1-terra): 시각적 추론, 컴퓨터 제어(Computer Use), 문서 작성 등에서 성능과 비용의 균형을 맞춘 중급 모델입니다.
• GPT-6 Luna (gpt-6-luna): 빠른 응답 속도와 낮은 비용이 필요한 대량 텍스트 분류·추출·요약 작업용 경량 모델입니다. 
[1] (https://openai.com/index/introducing-gpt-6-3-astra/)    
[2] (https://openai.com/index/gpt-6-astra/)    
[3] (https://developers.openai.com/api/docs/models/all)    
[4] (https://www.instagram.com/reel/DhHI2cBBwOG/)  
[5] (https://hgko-dev.tistory.com/636)  
(참고: 구형 모델인 GPT-4.5, GPT-5, o3 등은 순차적으로 서비스 종료(Retirement)되었거나 종료 절차를 밟고 있으며, 이 외에도 사이버 보안 특화 gpt-6-cyber, 생명과학 연구용 gpt-rosalind-research, 오픈 웨이트 모델 gpt-oss-120b/20b 등이 함께 운영됩니다.)   
[1] (https://help.openai.com/en/articles/9624314-model-release-notes)   
[2] (https://developers.openai.com/api/docs/models/all)

3. 한눈에 보는 모델명 변화 

• 과거 (~GPT-5.5): 기본 모델 + mini / nano (경량화 접미사) + o 시리즈 (추론 분리) 
• 현재 (GPT-5.6~GPT-6.3): Astra (초고난도) > Sol (플래그십) > Terra (균형) > Luna (경량) [1] (https://developers.openai.com/api/docs/models/all), [2] (https://blog.naver.com/design_anab/223843692443), [3] (https://www.gpters.org/news/post/gpt-5-6-congjeongri-sol-terra-luna-caiwa-gagyeog-geurigo-culsiil) 
특정 부분에 대해 더 자세히 살펴볼까요?
• API 가격 및 스펙 비교 (Astra·Sol·Terra·Luna별 토큰 단가와 선택 기준)  
• 특수 목적 모델 정리 (이미지 생성 GPT-Image-2.6, 실시간 음성 GPT-Realtime-2.1, 오픈소스 gpt-oss 등)  
• GPT-5에서 GPT-6로의 핵심 변화 (아키텍처·에이전트 기능 발전 상세)  
