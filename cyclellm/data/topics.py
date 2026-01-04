"""
Topic pools for explanation generation
"""

TOPICS = {
    'en': [
        # ===== Original examples =====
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

        # ===== Question-style variations (natural English) =====
        "What is artificial intelligence, really?",
        "What does climate change actually mean for everyday life?",
        "What is CRISPR, and why are people concerned about it?",
        "What exactly is a large language model?",
        "What does 'systemic risk' mean in finance?",

        "Can you explain how compound interest works like I'm new to investing?",
        "Can you walk me through how a transformer model processes text?",
        "Can you explain why sleep helps memory?",
        "Can you explain how recommendation algorithms seem to know my preferences?",
        "Can you explain why inflation feels worse than the numbers suggest?",

        "Why does leverage make losses grow so fast?",
        "Why do many mergers fail even when they look good on paper?",
        "Why does wind make cold weather feel colder?",
        "Why do distributed systems often sacrifice consistency?",
        "Why is correlation so often mistaken for causation?",

        "How is PoS actually different from PoW?",
        "How is pretraining different from fine-tuning in practice?",
        "How is a merger different from an acquisition?",
        "How is strong consistency different from eventual consistency?",
        "How is a habit different from a routine psychologically?",

        "What’s the intuition behind the bias–variance tradeoff?",
        "What’s the core idea of the CAP theorem?",
        "What’s happening in your brain when you feel nostalgia?",
        "What’s really going on when jet lag hits?",
        "What problem is climate policy ultimately trying to solve?",

        # ===== AI / ML =====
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

        # ===== Technical writing =====
        "Explain a technical system limitation in a neutral, non-blaming tone",
        "Write a postmortem-style explanation of a system outage focusing on lessons learned",
        "Explain technical tradeoffs clearly without making a recommendation",

        # ===== Translation / language =====
        "Explain why literal translation often sounds unnatural across languages",
        "Describe the challenges of translating uncertainty and hedging expressions",
        "Explain the difference between topic-prominent and subject-prominent languages",

        # ===== History =====
        "Explain the causes of World War I in a structured analytical way",
        "Describe how the Industrial Revolution changed everyday life",
        "Explain why empires tend to rise and eventually decline",
        "Describe the historical impact of the printing press",
        "Explain how historical narratives differ by perspective",

        # ===== Mergers & Acquisitions =====
        "Explain why companies pursue mergers and acquisitions",
        "Describe common risks involved in large-scale mergers",
        "Explain the difference between horizontal and vertical mergers",
        "Explain how cultural integration affects post-merger success",
        "Describe why many mergers fail to create expected value",
    ],

    'ko': [
        # ===== 기존 예시 =====
        "인공지능(AI)의 주요 접근법인 머신러닝과 딥러닝의 차이를 설명해주세요",
        "기후 변화가 농업과 해수면에 미치는 영향을 설명해주세요",
        "CRISPR 유전자 가위 기술의 원리와 윤리적 우려를 설명해주세요",
        "바젤 III(Basel III) 협약에서 자본비율 규제가 중요한 이유를 설명해주세요",
        "블록체인에서 작업증명(PoW)과 지분증명(PoS)의 차이를 설명해주세요",
        "반도체 제조 공정에서 노광(lithography)과 식각(etching)의 역할을 설명해주세요",
        "대규모 언어 모델(LLM)이 사전학습과 미세조정을 거치는 과정을 설명해주세요",
        "바쁜 직장인이 실천할 수 있는 건강한 식습관 3가지를 설명해주세요",
        "소셜 미디어의 추천 알고리즘이 사용자 참여도를 높이는 방식을 설명해주세요",
        "전기차 배터리의 충전 속도와 수명 간의 트레이드오프를 설명해주세요",
        "가계 예산을 세우고 부채를 효과적으로 관리하는 방법을 설명해주세요",
        "대중교통 노선 최적화에서 수요 예측이 어떻게 활용되는지 설명해주세요",
        "바람이 불면 체감온도가 낮아지는 이유를 친근하게 설명해주세요",
        "복리의 효과가 장기 투자에서 강력한 이유를 설명해주세요",
        "영어 공부를 꾸준히 하기 위한 실용적인 팁을 설명해주세요",
        "새 스마트폰을 일주일 사용해본 후 장단점을 설명해주세요",
        "충분한 수면이 기억력에 미치는 영향을 설명해주세요",
        "향수라는 감정이 심리적으로 강한 이유를 설명해주세요",
        "좋은 반전(plot twist)이 성립하는 조건을 설명해주세요",

        # ===== 질문 스타일 다양화 =====
        "인공지능이 정확히 뭐야?",
        "기후 변화가 실제로 우리 일상에 어떤 의미야?",
        "CRISPR 유전자 가위가 뭐길래 이렇게 논란이 많아?",
        "대규모 언어 모델이라는 게 도대체 뭐야?",
        "금융에서 시스템 리스크가 뭐라는 거야?",

        "복리가 왜 그렇게 대단한지 쉽게 설명해줘",
        "트랜스포머 모델이 텍스트를 처리하는 과정을 설명해봐",
        "왜 잠을 자면 기억력이 좋아지는지 설명해줘",
        "추천 알고리즘이 취향을 맞히는 게 어떻게 가능한지 설명해봐",
        "인플레이션이 숫자보다 더 심하게 느껴지는 이유가 뭐야?",

        "레버리지를 쓰면 왜 손실이 그렇게 빨리 커질까?",
        "잘 될 것 같던 인수합병이 왜 실패하는 경우가 많을까?",
        "바람만 불어도 왜 더 춥게 느껴질까?",
        "분산 시스템에서는 왜 일관성을 포기하는 선택을 할까?",
        "상관관계가 왜 자꾸 인과관계로 오해될까?",

        "작업증명하고 지분증명은 실제로 뭐가 다른 거야?",
        "사전학습이랑 미세조정은 어떻게 다른 거야?",
        "합병이랑 인수는 뭐가 다른 거야?",
        "강한 일관성과 최종적 일관성은 어떤 차이가 있어?",
        "습관이랑 루틴은 심리적으로 뭐가 다를까?",

        "편향-분산 트레이드오프의 핵심이 뭐야?",
        "CAP 정리에서 가장 중요한 아이디어가 뭐야?",
        "향수를 느낄 때 뇌에서는 무슨 일이 벌어질까?",
        "시차 적응이 안 될 때 몸에서는 어떤 변화가 일어나?",
        "기후 정책이 결국 해결하려는 문제가 뭐야?",

        # ===== AI / ML =====
        "편향-분산 트레이드오프를 과적합 예시로 설명해주세요",
        "생성 모델과 판별 모델의 차이를 설명해주세요",
        "트랜스포머 구조가 RNN보다 대규모 학습에 유리한 이유를 설명해주세요",
        "사전학습과 미세조정의 역할 차이를 설명해주세요",
        "치명적 망각 현상과 완화 방법을 설명해주세요",
        "대규모 언어 모델에서 정렬 문제가 발생하는 이유를 설명해주세요",
        "BLEU나 ROUGE 지표의 한계를 설명해주세요",

        # ===== 시스템 =====
        "운영체제가 가상 메모리로 메모리를 관리하는 방식을 설명해주세요",
        "프로세스와 스레드의 차이를 설명해주세요",
        "CAP 정리를 분산 시스템 예시로 설명해주세요",
        "강한 일관성과 최종적 일관성의 차이를 설명해주세요",
        "분산 시스템에서 장애 허용성을 확보하는 방법을 설명해주세요",
        "동시성 버그가 재현하기 어려운 이유를 설명해주세요",

        # ===== 경제 / 금융 =====
        "통화정책이 실물경제에 전달되는 과정을 설명해주세요",
        "양적 완화가 자산 가격에 미치는 영향을 설명해주세요",
        "시스템 리스크의 개념을 설명해주세요",
        "레버리지가 수익과 손실을 증폭시키는 이유를 설명해주세요",
        "명목 가치와 실질 가치의 차이를 설명해주세요",

        # ===== 법 / 규제 =====
        "규제에서 비례성 원칙이 중요한 이유를 설명해주세요",
        "국가별 규제가 다른 이유를 설명해주세요",
        "제품 결함으로 인한 법적 책임을 설명해주세요",
        "규제 불확실성이 기업에 리스크가 되는 이유를 설명해주세요",

        # ===== 철학 / 사회 =====
        "의식과 자기 인식의 차이를 설명해주세요",
        "심신 문제가 다루는 핵심 질문을 설명해주세요",
        "자유의지를 양립론 관점에서 설명해주세요",
        "언어가 사고에 영향을 미친다는 주장을 설명해주세요",
        "사회 규범이 형성되는 과정을 설명해주세요",

        # ===== 역사 =====
        "제1차 세계대전의 원인을 구조적으로 설명해주세요",
        "산업혁명이 일상생활을 어떻게 바꾸었는지 설명해주세요",
        "제국이 흥망을 반복하는 이유를 설명해주세요",
        "인쇄술이 사회에 미친 영향을 설명해주세요",

        # ===== 인수합병(M&A) =====
        "기업이 인수합병을 추진하는 이유를 설명해주세요",
        "대형 인수합병의 주요 리스크를 설명해주세요",
        "수평적 합병과 수직적 합병의 차이를 설명해주세요",
        "합병 이후 조직 문화 통합이 중요한 이유를 설명해주세요",
        "많은 M&A가 기대한 성과를 내지 못하는 이유를 설명해주세요",
    ],
}
