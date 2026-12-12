---
layout: post
title: "Secure-Instruct: 안전한 코드를 합성해서 가르치기"
date: 2026-09-07 03:00:00 +0900
description: "사이버 보안 LLM 시리즈 #27 — CWE 문서를 시드로 44개 약점을 덮는다. 그리고 학습 데이터와 평가 벤치마크를 같은 팀이 만들 때 생기는 문제"
categories: [paper]
tags: [llm, cybersecurity, security, dataset, secure-coding, synthetic-data, paper]
giscus_comments: true
related_posts: true
featured: false
---

> [Secure-Instruct: An Automated Pipeline for Synthesizing Instruction-Tuning Datasets Using LLMs for Secure Code Generation](https://arxiv.org/abs/2510.07189) (Li et al., Concordia University, arXiv 2025)

# Introduction

25편 [SVEN](/blog/2026/sven/)은 803쌍, 26편 [SafeCoder](/blog/2026/safecoder/)는 465개(선행 연구 합산 1,268개)로 안전율을 90%대까지 올렸다. 검증된 소량이 통한다는 이 시리즈의 반복 패턴이 여기서도 성립했다.

그런데 두 데이터셋에는 공통 약점이 있다. **작고 불균형하다.**

- SVEN: 9개 CWE, 2개 언어
- SafeCoder: 23~25개 CWE, 6개 언어

CWE는 수백 종이고 실무 언어는 더 많다. 수집 기반 접근은 **GitHub에 그런 커밋이 존재해야만** 데이터를 얻는다. 드문 약점 유형이나 인기 없는 언어는 영원히 비어 있다.

Secure-Instruct는 이것을 데이터 부족 문제로 규정하고 **합성**으로 푼다. 시드는 **MITRE의 CWE 문서**다 — 20편 [SecKnowledge](/blog/2026/secknowledge-cyberpal/)가 지식베이스를 인스트럭션으로 번역한 것과 같은 자산을 쓴다.

결과는 **44개 CWE, 78개 CWE-언어 조합**이다. SafeCoder의 두 배 가까운 커버리지다.

이 편은 그 방법과, 합성 데이터가 안는 순환성, 그리고 **학습 데이터와 평가 벤치마크를 같은 팀이 만들 때** 생기는 문제를 다룬다.

---

# Method — 두 갈래 합성

시드는 MITRE CWE 문서다. 각 약점의 정의, 예시 코드, 완화 방법이 정리되어 있다.

여기서 두 방향으로 데이터를 만든다.

| 갈래               | 방법                               | 산출물                                                  |
| ------------------ | ---------------------------------- | ------------------------------------------------------- |
| **취약 코드 주도** | 취약한 코드를 만든 뒤 **수리한다** | **856개** 검증된 (취약, 수정) 쌍<br/>25개 CWE, 6개 언어 |
| **안전 코드 주도** | 안전한 구현을 **직접 생성한다**    | **15,600개** 안전 코드 스니펫<br/>44개 CWE, 78개 조합   |

## 취약 코드 주도 — 일부러 취약하게 만든다

첫 번째 갈래가 흥미롭다. **먼저 취약한 코드를 생성하고, 그것을 고쳐서 쌍을 만든다.**

22편 [CyberForge](/blog/2026/cyberforge/)의 취약점 주입과 같은 발상이다. 거기서도 취약점을 만들어내는 도구로 **고치는 능력**을 학습시켰다. 여기서도 취약 코드 생성이 방어 데이터의 재료가 된다.

25편 SVEN에서 정리한 dual-use 층위표를 떠올리면, 이 파이프라인은 **취약 코드 생성기를 내장하고 있다.** 논문의 목적은 방어이지만, 파이프라인의 절반은 그 자체로 취약 코드를 찍어낸다.

856쌍이 SVEN(803쌍)·SafeCoder(465개)와 비슷한 규모라는 점도 눈에 띈다. **검증을 거치면 결국 이 자릿수로 수렴한다.**

## 안전 코드 주도 — 쌍 없이 안전한 예시만

두 번째 갈래는 쌍을 만들지 않는다. CWE 문서를 보고 **그 약점을 피한 안전한 구현**을 직접 생성한다.

$$15{,}600 \ \text{스니펫} \ / \ 78 \ \text{CWE-언어 조합} = 200 \ \text{스니펫/조합}$$

쌍이 없으므로 26편 SafeCoder의 반우도 손실은 쓸 수 없다. 대신 **양성 예시만으로 넓게 덮는다.** 이 갈래가 44개 CWE 커버리지를 만든다.

두 갈래의 역할 분담이 명확하다.

| 갈래           | 규모   | 강점                   | 역할     |
| -------------- | ------ | ---------------------- | -------- |
| 취약 코드 주도 | 856쌍  | 대조 학습 가능, 정밀   | **깊이** |
| 안전 코드 주도 | 15,600 | 넓은 CWE·언어 커버리지 | **너비** |

---

# CWEBench — 평가도 함께 만들었다

논문은 평가용 벤치마크 **CWEBench**도 함께 만들었다.

| 항목     | 값       |
| -------- | -------- |
| 시나리오 | **93개** |
| CWE      | **44종** |
| 언어     | **6종**  |

26편 SafeCoder의 60개 시나리오, 25편 SVEN의 18개 시나리오와 비교하면 확장이다. CWE 44종은 이 분야에서 가장 넓은 평가 범위다.

**그런데 여기에 문제가 있다.** 학습 데이터와 평가 벤치마크를 같은 팀이, 같은 시드(MITRE CWE 문서)로, 같은 시기에 만들었다.

$$\text{학습 데이터} \xleftarrow{\text{MITRE CWE}} \text{시드} \xrightarrow{\text{MITRE CWE}} \text{평가 벤치마크}$$

학습 데이터가 44개 CWE를 덮고, 평가 벤치마크도 같은 44개 CWE를 다룬다. **분포 일치가 설계상 보장되어 있다.**

20편 [SecKnowledge](/blog/2026/secknowledge-cyberpal/)에서 다룬 구분을 여기 적용하면, CWEBench 점수는 **학습 정렬 과제(training-aligned)** 에 가깝다. SecKnowledge는 학습 정렬 과제 24%와 공개 벤치마크 10%를 나란히 보고했는데, Secure-Instruct의 주된 수치는 전자에 해당한다.

논문이 CWEval이라는 외부 벤치마크에서도 결과를 보고한 것은 그래서 중요하다. 아래에서 두 결과를 나눠 본다.

---

# Experiments

네 모델을 평가했다 — CodeLlama-7B, CodeGen2-7B, Mistral-7B, StarCoder-1B.

## CWEBench (자체 벤치마크) — 안전 코드 비율

| 모델         | 사전학습 | Secure-Instruct 후 | 상대 개선  |
| ------------ | -------- | ------------------ | ---------- |
| CodeLlama-7B | 47.6%    | **69.8%**          | **+46.6%** |
| Mistral-7B   | 51.5%    | **66.4%**          | **+28.9%** |
| 평균         | —        | —                  | **+28.5%** |

SafeCoder 대비로는 평균 **+12.6%** 다.

## CWEval (외부 벤치마크) — Func-Sec@1

SafeCoder 대비 평균 **+140.8%**. CodeLlama-7B에서 +157.3%, Mistral-7B에서 +46.4%다.

## 두 숫자를 어떻게 읽을 것인가

**+12.6%와 +140.8%.** 같은 비교(SafeCoder 대비)인데 10배 차이다. 이 격차를 이해해야 한다.

지표가 다르기 때문이다.

| 지표                  | 무엇을 재나                           | 기준선        |
| --------------------- | ------------------------------------- | ------------- |
| CWEBench 안전 비율    | 생성 코드가 안전한 비율               | 높음 (47~51%) |
| **CWEval Func-Sec@1** | **기능적으로 올바르면서 동시에 안전** | **낮음**      |

Func-Sec@1은 훨씬 엄격하다. 코드가 **동작하면서** 안전해야 한다. 기준선이 낮으므로 상대 개선율이 크게 나온다.

19편 [RedSage](/blog/2026/redsage/)에서 지적한 문제가 여기서도 나온다. **상대 개선율과 절대 점수를 섞어 읽으면 안 된다.** +140.8%는 인상적으로 들리지만, 기준선이 5%였다면 12%가 됐다는 뜻일 수 있다.

그럼에도 **Func-Sec@1을 보고했다는 것 자체가 이 논문의 강점**이다. 25편 SVEN과 26편 SafeCoder는 기능적 정확성을 별도 벤치마크(HumanEval)로 따로 쟀지, **같은 코드에 대해 안전성과 기능성을 동시에** 요구하지 않았다. 실무에서 필요한 것은 후자다.

---

# 분석

## 세 세대의 정리

| 축            | SVEN (25편)         | SafeCoder (26편)      | **Secure-Instruct**    |
| ------------- | ------------------- | --------------------- | ---------------------- |
| 개입 지점     | 조향 벡터           | 인스트럭션 튜닝       | 인스트럭션 튜닝        |
| 데이터 출처   | **사람 수동 검수**  | **자동 수집(GitHub)** | **LLM 합성(CWE 시드)** |
| 규모          | 803쌍               | 465개 (합산 1,268)    | 856쌍 + 15,600 스니펫  |
| CWE 커버리지  | 9종                 | 23~25종               | **44종**               |
| 언어          | 2종                 | 6종                   | 6종 (78개 조합)        |
| 평가 시나리오 | 18                  | 60                    | **93**                 |
| 기능성+안전성 | 별도 측정           | 별도 측정             | **Func-Sec@1 통합**    |
| 역방향 가능성 | **명시적으로 시연** | 논의 없음             | 논의 없음              |

세대가 갈수록 **커버리지가 넓어지고 데이터 출처가 사람에서 멀어진다.** 수동 검수 → 자동 수집 → LLM 합성이다.

## 합성의 순환성

이것이 Secure-Instruct의 근본 한계다.

15,600개의 "안전한 코드"는 **LLM이 안전하다고 믿는 코드**다. 그 모델이 모르는 취약점 유형은 데이터에도 없고, 그 모델이 안전하다고 잘못 믿는 패턴은 데이터에 그대로 들어간다.

10편 [CyberMetric](/blog/2026/cybermetric/)에서 문항 생성의 순환성을 지적했는데, 여기서는 **생성 쪽에서 같은 문제**가 나타난다.

| 층위        | 순환성의 형태                                   |
| ----------- | ----------------------------------------------- |
| 평가 (10편) | LLM이 만든 문항을 LLM이 푼다                    |
| **학습**    | **LLM이 만든 "안전한 코드"로 LLM을 학습시킨다** |

다만 완화 요인이 둘 있다.

1. **시드가 MITRE CWE 문서다.** 사람이 정리한 권위 있는 약점 분류에서 출발하므로, 무엇을 피해야 하는지는 외부에서 온다.
2. **취약 코드 주도 갈래는 검증됐다.** 856쌍은 "검증된(verified)" 쌍이다. 15,600 스니펫 쪽이 검증이 약하다.

24편 [CleanVul](/blog/2026/cleanvul/)에서 정리한 기준으로 보면, 이것은 **판별이 아니라 생성**이므로 순환 위험이 더 크다. CleanVul은 커밋 메시지라는 사람의 의도를 힌트로 썼지만, 여기에는 그런 외부 신호가 없다.

## 그럼에도 이 방향이 필요한 이유

수집 기반 접근으로는 **드문 CWE를 영원히 못 덮는다.** GitHub에 그 취약점의 수정 커밋이 없으면 데이터가 없다.

합성은 그 벽을 넘는다. 44개 CWE, 78개 CWE-언어 조합은 수집으로는 도달하기 어려운 커버리지다. 22편 CyberForge가 "실제 취약점 분포는 메모리 안전성에 편중되는데 합성은 그 편중을 교정할 수 있다"고 한 것과 같은 논리다.

**정확도는 수집이, 커버리지는 합성이 낫다.** 856쌍(검증)과 15,600 스니펫(넓음)을 함께 쓰는 이 논문의 설계가 그 절충이다.

---

# 한계

- **자체 벤치마크 의존.** 학습 데이터와 CWEBench가 같은 시드에서 나왔다. 주된 성능 수치(+28.5%)는 학습 정렬 과제의 숫자로 읽어야 한다.
- **15,600 스니펫의 검증이 약하다.** 856쌍은 "검증됐다"고 명시하지만, 안전 코드 주도 갈래의 품질 보증은 상대적으로 얇다.
- **상대 개선율 위주 보고.** +140.8%는 기준선 없이는 해석할 수 없다.
- **역방향 논의 없음.** 856쌍의 (취약, 수정) 쌍은 뒤집으면 (수정, 취약) 쌍이다. 게다가 이 파이프라인은 **취약 코드 생성기를 내장**하고 있어, 25편 SVEN보다 오히려 직접적이다.
- **평가 모델이 7B 이하**다. 실제 코딩 어시스턴트로 쓰이는 대형 모델에서 같은 결과가 나오는지는 미검증이다.

---

# Conclusion

Secure-Instruct는 시큐어 코드 학습 데이터의 병목 — **수집 가능한 것만 데이터가 된다** — 을 합성으로 넘었다. MITRE CWE 문서를 시드로 44개 약점, 78개 CWE-언어 조합을 덮었고, Func-Sec@1이라는 통합 지표로 "동작하면서 안전한" 코드를 직접 겨냥했다.

대가는 순환성이다. LLM이 만든 안전한 코드로 LLM을 가르치면, 그 모델이 모르는 취약점은 영원히 남는다. 그리고 학습 데이터와 평가 벤치마크가 같은 시드에서 나왔다는 점은 성능 수치를 조심해서 읽어야 할 이유다.

10부를 여기서 마친다. 세 편이 조향(SVEN) → 통합 튜닝(SafeCoder) → 합성 확장(Secure-Instruct)으로 발전했고, 안전율을 47~59%에서 90%대까지 올렸다. 그러나 25편이 처음 보여준 대칭은 해결되지 않았다. **59.1%를 92.3%로 만드는 방법과 36.8%로 만드는 방법은 같다.**

마지막 11부는 이 시리즈에서 가장 불편한 데이터셋이다. 28편 [CAI Dataset](/blog/2026/cai-dataset-ethics/)은 실제 보안 실무자들이 14개월간 남긴 **23만 세션, 2,600만 프롬프트**를 CC0로 공개했는데, 그 안에는 운영자들이 붙여넣은 **라이브 자격 증명과 프로덕션 호스트명**이 들어 있다. 데이터를 만드는 행위 자체가 사고였을 때 우리는 무엇을 해야 하는가.

---

# 참고 문헌

- Li et al., 2025. [Secure-Instruct: An Automated Pipeline for Synthesizing Instruction-Tuning Datasets Using LLMs for Secure Code Generation](https://arxiv.org/abs/2510.07189). Concordia University.
- He, Vero, Krasnopolska, Vechev, 2024. [SafeCoder](https://arxiv.org/abs/2402.09497). ICML 2024. — 비교 기준.
- He & Vechev, 2023. [SVEN](https://arxiv.org/abs/2302.05319). ACM CCS 2023.
- [CWE (MITRE)](https://cwe.mitre.org/) — 합성의 시드.
- [CWEval](https://github.com/Co1lin/CWEval) — 기능성·안전성 통합 평가 벤치마크.

---

# 사이버 보안 LLM 시리즈

이 글은 사이버 보안 LLM 시리즈의 스물일곱 번째 글이다.

**1부. 지형과 사건**

<ol start="1">
  <li><a href="/blog/2026/cybersecurity-llm/">사이버 보안에서의 LLM</a> — 공격·방어·평가의 지형, 28편 전체의 지도</li>
  <li><a href="/blog/2026/claude-mythos/">Claude Mythos</a> — 자율 취약점 발견의 변곡점</li>
</ol>

**2부. 자율 공격 역량을 재는 벤치마크**

<ol start="3">
  <li><a href="/blog/2026/cybench/">Cybench (2024)</a> — 프로 CTF 40과제와 First Solve Time</li>
  <li><a href="/blog/2026/cve-bench/">CVE-Bench (2025)</a> — 실제 critical CVE를 자율 익스플로잇</li>
  <li><a href="/blog/2026/autoadvexbench/">AutoAdvExBench (2025)</a> — 적대적 예제 방어를 자율적으로 깨기</li>
</ol>

**3부. 종합·지식 벤치마크**

<ol start="6">
  <li><a href="/blog/2026/caibench/">CAIBench (2025)</a> — 다섯 차원 통합 메타 벤치마크, 스캐폴딩 2.6배</li>
  <li><a href="/blog/2026/cyberseceval/">CyberSecEval 1–3 (2023–2024)</a> — dual-use를 정면으로 다룬 Purple Llama</li>
  <li><a href="/blog/2026/ctibench/">CTIBench (2024)</a> — 위협 인텔리전스 다섯 과제</li>
  <li><a href="/blog/2026/secbench/">SecBench (2024)</a> — 4.7만 문항 지식·추론, KR−LR 격차</li>
</ol>

**4부. 지식 벤치마크 3종**

<ol start="10">
  <li><a href="/blog/2026/cybermetric/">CyberMetric (2024)</a> — 1만 문항 RAG 생성, LLM이 사람 전문가를 이겼다</li>
  <li><a href="/blog/2026/seceval/">SecEval (2023)</a> — 강의 교재를 시드로, 그리고 문서화의 문제</li>
  <li><a href="/blog/2026/secure-benchmark/">SECURE (2024)</a> — ICS 특화, 모른다고 말할 수 있는가</li>
</ol>

**5부. 실행 벤치마크 3종**

<ol start="13">
  <li><a href="/blog/2026/nyu-ctf-bench/">NYU CTF Bench (2024)</a> — CSAW 7년치 200과제, 정답률 5%</li>
  <li><a href="/blog/2026/autopenbench/">AutoPenBench (2024)</a> — 침투 테스트, 자율 21% vs 반자율 64%</li>
  <li><a href="/blog/2026/cybergym/">CyberGym (2025)</a> — 실제 취약점 1,507개, 그리고 쏟아진 제로데이</li>
</ol>

**6부. 벤치마크를 의심한다**

<ol start="16">
  <li><a href="/blog/2026/security-benchmark-pitfalls/">벤치마크를 어떻게 속이는가</a> — 취약성·시간적 노후화·런타임 불확실성</li>
</ol>

**7부. 학습 코퍼스와 인스트럭션**

<ol start="17">
  <li><a href="/blog/2026/security-training-data-landscape/">학습 데이터 지형도</a> — 다섯 층위와 세 개의 병목</li>
  <li><a href="/blog/2026/primus/">Primus (EMNLP 2025)</a> — 전 학습 단계를 덮은 첫 오픈소스 컬렉션</li>
  <li><a href="/blog/2026/redsage/">RedSage (ICLR 2026)</a> — 11.8B 토큰으로 만든 보안 제너럴리스트</li>
  <li><a href="/blog/2026/secknowledge-cyberpal/">SecKnowledge / CyberPal.AI (2024)</a> — 지식베이스를 40만 건의 인스트럭션으로</li>
</ol>

**8부. 실행 가능한 학습 환경**

<ol start="21">
  <li><a href="/blog/2026/ctf-dojo/">CTF-Dojo (2025)</a> — 검증된 궤적 486건으로 오픈웨이트 최고 성능</li>
  <li><a href="/blog/2026/cyberforge/">CyberForge (2026)</a> — 취약점을 주입해 학습 환경을 찍어내다</li>
</ol>

**9부. 취약점 데이터 품질**

<ol start="23">
  <li><a href="/blog/2026/primevul/">PrimeVul (ICSE 2025)</a> — F1 68.26%가 3.09%가 되는 과정</li>
  <li><a href="/blog/2026/cleanvul/">CleanVul (2025)</a> — LLM으로 tangled commit의 노이즈를 걷어내다</li>
</ol>

**10부. 시큐어 코드 학습 데이터**

<ol start="25">
  <li><a href="/blog/2026/sven/">SVEN (CCS 2023)</a> — 같은 데이터로 92.3%도 36.8%도</li>
  <li><a href="/blog/2026/safecoder/">SafeCoder (ICML 2024)</a> — 1억 4500만 커밋에서 465개를 건져 90%로</li>
  <li><strong>(현재 글)</strong> Secure-Instruct (2025) — 안전한 코드를 합성해서 가르치기</li>
</ol>

**11부. 데이터 윤리**

<ol start="28">
  <li><a href="/blog/2026/cai-dataset-ethics/">CAI Dataset (2026)</a> — 23만 세션과 데이터 윤리</li>
</ol>

본 시리즈는 28편으로 구성된다.
