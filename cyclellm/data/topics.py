"""
Topic pools for explanation generation
"""

TOPICS = {
    'en': [
        # ===== Original examples (kept as-is) =====
        "Explain artificial intelligence and its main approaches",
        "Describe climate change effects and adaptation strategies",
        "Explain how CRISPR gene editing works and its risks",
        "Explain the Basel III framework and why capital ratios matter",
        "Summarize how blockchain consensus works (PoW vs PoS)",
        "Describe semiconductor manufacturing at a high level",
        "Explain how large language models are trained and evaluated",
        "Give advice on healthy eating habits for busy adults",
        "Explain how social media recommendation algorithms work",
        "Talk about electric vehicles: batteries, charging, and tradeoffs",
        "Explain how to plan a budget and manage debt",
        "Describe how public transportation systems are optimized",
        "Write a casual chat-style explanation of why the weather feels colder with wind (wind chill)",
        "Write a short Reddit-style comment explaining why compound interest is powerful",
        "Write a community forum reply giving practical tips for learning English consistently",
        "Write a YouTube-comment-like mini review of a smartphone after one week of use",
        "Write a friendly Discord message explaining why sleep affects memory",
        "Explain nostalgia as a psychological phenomenon in a slightly literary tone",
        "Explain what makes a good plot twist in storytelling",

        # ===== AI / ML (more concrete & technical) =====
        "Explain the bias–variance tradeoff using a simple machine learning example",
        "Describe the difference between generative and discriminative models with use cases",
        "Explain why transformer architectures scale better than RNNs in large NLP models",
        "Explain the role of pretraining versus fine-tuning when building large language models",
        "Describe catastrophic forgetting and give two common mitigation strategies",
        "Explain alignment challenges in large language models using practical examples",
        "Explain why common NLP evaluation metrics like BLEU or ROUGE can be misleading",

        # ===== Systems / Computer Science =====
        "Explain how operating systems manage memory using virtual memory and paging",
        "Describe the difference between processes and threads from a system perspective",
        "Explain the CAP theorem using a real-world distributed system example",
        "Describe eventual consistency versus strong consistency in distributed databases",
        "Explain how large-scale distributed systems achieve fault tolerance",
        "Explain why concurrency bugs are difficult to detect and reproduce",

        # ===== Economics / Finance =====
        "Explain the transmission mechanism of monetary policy step by step",
        "Describe how quantitative easing affects asset prices and financial markets",
        "Explain systemic risk in the financial system with an illustrative example",
        "Explain why leverage amplifies both gains and losses in investing",
        "Describe the difference between nominal values and real values with examples",

        # ===== Law / Regulation =====
        "Explain the principle of proportionality in regulation using a policy example",
        "Describe how regulatory compliance differs across countries for global companies",
        "Explain legal liability in the context of product design and safety",
        "Explain why regulatory ambiguity creates long-term business risk",

        # ===== Life Science / Medicine =====
        "Explain the difference between genotype and phenotype in simple biological terms",
        "Describe how randomized controlled trials are designed and evaluated",
        "Explain what statistical significance means in medical research",
        "Explain why correlation does not imply causation using a medical example",

        # ===== Philosophy / Cognitive Science =====
        "Explain the difference between consciousness and self-awareness in cognitive science",
        "Describe the mind–body problem in philosophy in an accessible way",
        "Explain free will from a compatibilist perspective with everyday examples",
        "Explain how language can shape thought according to linguistic theories",

        # ===== Social Science =====
        "Explain how social norms emerge and stabilize within societies",
        "Describe collective action problems using real-world cases",
        "Explain the tragedy of the commons with a modern example",

        # ===== Technical writing / tone control =====
        "Explain a technical system limitation in a neutral, non-blaming tone",
        "Write a postmortem-style explanation of a system outage focusing on lessons learned",
        "Explain technical tradeoffs clearly without making a recommendation",

        # ===== Translation / language (meta) =====
        "Explain why literal translation often sounds unnatural across languages",
        "Describe the challenges of translating uncertainty and hedging expressions",
        "Explain the difference between topic-prominent and subject-prominent languages",
    ],

    'ko': [
        # ===== 일상 / 생활 =====
        "인공지능(AI)의 주요 접근법인 머신러닝과 딥러닝의 차이를 설명해주세요",
        "기후 변화가 농업과 해수면에 미치는 영향을 설명해주세요",
        "CRISPR 유전자 가위 기술의 원리와 윤리적 우려를 설명해주세요",
        "바젤 III(Basel III) 협약에서 자본비율 규제가 중요한 이유를 설명해주세요",
        "블록체인에서 작업증명(PoW)과 지분증명(PoS)의 차이를 설명해주세요",
        "반도체 제조 공정에서 노광(lithography)과 식각(etching)의 역할을 설명해주세요",
        "대규모 언어 모델(LLM)이 사전학습(pretraining)과 미세조정(fine-tuning)을 거치는 과정을 설명해주세요",
        "바쁜 직장인이 실천할 수 있는 건강한 식습관 3가지를 설명해주세요",
        "소셜 미디어의 추천 알고리즘이 사용자 참여도를 높이는 방식을 설명해주세요",
        "전기차 배터리의 충전 속도와 수명 간의 트레이드오프(tradeoff)를 설명해주세요",
        "가계 예산을 세우고 부채를 효과적으로 관리하는 방법을 설명해주세요",
        "대중교통 노선 최적화에서 수요 예측과 환승 편의가 고려되는 방식을 설명해주세요",
        "바람이 불면 체감온도(wind chill)가 낮아지는 이유를 친근하게 설명해주세요",
        "복리(compound interest)의 효과가 장기 투자에서 강력한 이유를 설명해주세요",
        "영어 공부를 매일 꾸준히 하기 위한 실용적인 팁을 설명해주세요",
        "새 스마트폰을 일주일 사용해본 후의 장단점을 간단히 설명해주세요",
        "충분한 수면이 기억력과 학습 능력에 영향을 주는 이유를 설명해주세요",
        "향수(nostalgia)라는 감정이 심리적으로 강하게 느껴지는 이유를 설명해주세요",
        "스토리텔링에서 좋은 반전(plot twist)이 성립하는 조건을 설명해주세요",

        # ===== AI / ML =====
        "편향-분산 트레이드오프(bias-variance tradeoff)를 과적합 예시로 설명해주세요",
        "생성 모델(generative model)과 판별 모델(discriminative model)의 차이를 설명해주세요",
        "트랜스포머(Transformer) 구조가 RNN보다 대규모 학습에 유리한 이유를 설명해주세요",
        "언어 모델에서 사전학습(pretraining)과 미세조정(fine-tuning)의 역할 차이를 설명해주세요",
        "치명적 망각(catastrophic forgetting) 현상과 이를 완화하는 방법을 설명해주세요",
        "대규모 언어 모델에서 정렬(alignment) 문제가 발생하는 이유를 설명해주세요",
        "BLEU나 ROUGE 같은 자동 평가 지표가 번역 품질을 완벽히 측정하지 못하는 이유를 설명해주세요",

        # ===== 시스템 / 컴퓨터공학 =====
        "운영체제가 가상 메모리(virtual memory)와 페이징(paging)으로 메모리를 관리하는 방식을 설명해주세요",
        "프로세스(process)와 스레드(thread)의 차이를 메모리 공유 관점에서 설명해주세요",
        "CAP 정리(CAP theorem)를 분산 데이터베이스 사례로 설명해주세요",
        "강한 일관성(strong consistency)과 최종적 일관성(eventual consistency)의 차이를 설명해주세요",
        "분산 시스템에서 장애 허용성(fault tolerance)을 확보하는 복제 전략을 설명해주세요",
        "동시성 버그(concurrency bug)가 재현하기 어려운 이유를 경쟁 조건(race condition) 예시로 설명해주세요",

        # ===== 경제 / 금융 =====
        "중앙은행의 통화정책이 금리를 통해 실물경제에 전달되는 과정을 설명해주세요",
        "양적 완화(QE)가 채권 시장과 자산 가격에 미치는 영향을 설명해주세요",
        "금융 시스템에서 시스템 리스크(systemic risk)가 발생하는 원인을 설명해주세요",
        "레버리지(leverage)가 투자 수익과 손실을 동시에 증폭시키는 원리를 설명해주세요",
        "명목 가치(nominal value)와 실질 가치(real value)의 차이를 인플레이션 예시로 설명해주세요",

        # ===== 법 / 규제 =====
        "규제에서 비례성 원칙(proportionality)이 적용되는 사례를 설명해주세요",
        "다국적 기업이 국가별로 상이한 규제를 준수해야 하는 이유를 설명해주세요",
        "제품 결함으로 인한 법적 책임(product liability)이 발생하는 조건을 설명해주세요",
        "규제 불확실성이 기업의 장기 투자 결정에 리스크가 되는 이유를 설명해주세요",

        # ===== 생명과학 / 의학 =====
        "유전자형(genotype)과 표현형(phenotype)의 차이를 눈 색깔 예시로 설명해주세요",
        "무작위 대조 실험(RCT)에서 대조군과 실험군을 나누는 이유를 설명해주세요",
        "의학 연구에서 p-값과 통계적 유의성(statistical significance)의 의미를 설명해주세요",
        "상관관계(correlation)와 인과관계(causation)의 차이를 의학 연구 예시로 설명해주세요",

        # ===== 철학 / 인지과학 =====
        "인지과학에서 의식(consciousness)과 자기 인식(self-awareness)의 차이를 설명해주세요",
        "철학에서 심신 문제(mind-body problem)가 다루는 핵심 질문을 설명해주세요",
        "양립론(compatibilism) 관점에서 자유의지를 일상적인 선택 예시로 설명해주세요",
        "사피어-워프 가설(Sapir-Whorf hypothesis)에서 언어가 사고에 영향을 미친다는 주장을 설명해주세요",

        # ===== 사회과학 =====
        "사회 규범(social norms)이 형성되고 유지되는 메커니즘을 설명해주세요",
        "집단 행동 문제(collective action problem)가 발생하는 이유를 환경 문제 예시로 설명해주세요",
        "공유지의 비극(tragedy of the commons)을 어업 자원 고갈 예시로 설명해주세요",

        # ===== 기술 글쓰기 =====
        "API 응답 속도가 느려진 기술적 원인을 중립적인 톤으로 설명해주세요",
        "서버 장애 사후 분석(postmortem)에서 재발 방지를 위한 교훈을 정리하는 방법을 설명해주세요",
        "클라우드와 온프레미스(on-premise) 배포의 장단점을 비교 설명해주세요",

        # ===== 번역 / 언어 =====
        "직역(literal translation)이 부자연스럽게 느껴지는 이유를 문화적 맥락에서 설명해주세요",
        "완곡 표현(hedging)을 번역할 때 뉘앙스를 유지하기 어려운 이유를 설명해주세요",
        "한국어 같은 주제 중심 언어와 영어 같은 주어 중심 언어의 구조적 차이를 설명해주세요",
    ],
}
