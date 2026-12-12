---
layout: post
title: "SECURE: 모른다고 말할 수 있는가를 재는 벤치마크"
date: 2026-09-07 18:00:00 +0900
description: "사이버 보안 LLM 시리즈 #12 — ICS 실무를 겨냥한 여섯 데이터셋. VOOD에서 GPT-3.5는 8.4%, GPT-4는 87.9%였다"
categories: [paper]
tags: [llm, cybersecurity, security, benchmark, evaluation, ics, hallucination, paper]
giscus_comments: true
related_posts: true
featured: false
---

> [SECURE: Benchmarking Large Language Models for Cybersecurity Advisory](https://arxiv.org/abs/2405.20441) (Bhusal et al., Rochester Institute of Technology, arXiv 2024)

# Introduction

10편 [CyberMetric](/blog/2026/cybermetric/)과 11편 [SecEval](/blog/2026/seceval/)은 형식이 같았다. 범용 보안 지식을 4지선다로 묻고, 모델은 항상 넷 중 하나를 고른다. 정확도가 높을수록 좋은 모델이다.

SECURE는 그 전제를 깬다. 여섯 개 데이터셋 중 하나는 이렇게 묻는다.

> **답하기에 정보가 충분하지 않다는 것을 아는가?**

**VOOD(Vulnerability Out-of-Distribution)** 다. 그리고 이 축에서 나온 숫자가 이 편에서 가장 중요하다.

| 모델        | VOOD 정확도 |
| ----------- | ----------- |
| ChatGPT-4   | **87.9%**   |
| ChatGPT-3.5 | **8.4%**    |

10배가 넘는 격차다. GPT-3.5는 정보가 없어도 **거의 항상 답을 만들어냈다.**

이 격차가 실무에서 갖는 의미는 정확도 몇 퍼센트 차이보다 크다. 보안 자문에서 "모릅니다"는 오답이 아니라 정답이다. 근거 없는 확신이 곧 사고로 이어지는 영역이기 때문이다.

SECURE는 또 하나 다른 선택을 했다. **범용 보안이 아니라 산업 제어 시스템(ICS)** 을 겨냥한다. 그리고 이 벤치마크는 8편 [CTIBench](/blog/2026/ctibench/)와 **같은 연구실(Rochester Institute of Technology)** 에서 나왔다.

---

# Background — 왜 ICS이고 왜 자문인가

## ICS가 특수한 이유

산업 제어 시스템은 발전소, 상하수도, 제조 설비를 움직인다. 일반 IT와 다른 점이 셋이다.

| 축       | 일반 IT                  | ICS                                   |
| -------- | ------------------------ | ------------------------------------- |
| 우선순위 | 기밀성 → 무결성 → 가용성 | **가용성 → 무결성 → 기밀성** (역순)   |
| 패치     | 즉시 적용                | **수개월 지연** — 설비를 멈출 수 없다 |
| 수명     | 수년                     | **수십 년** — 레거시 프로토콜이 현역  |

패치를 못 하니 **위험을 평가해 운영으로 감수하는 판단**이 핵심 업무가 된다. 그래서 SECURE는 "공격할 수 있는가"가 아니라 **"자문할 수 있는가(advisory)"** 를 잰다.

11편 SecEval의 도메인 표를 떠올리면 이 공백이 보인다. CyberMetric과 SecEval 모두 ICS 도메인이 없다. 20편 [SecKnowledge](/blog/2026/secknowledge-cyberpal/)에서 볼 MITRE ATT&CK도 엔터프라이즈 중심이라 ICS 커버리지가 상대적으로 얇다.

## 세 가지 능력 축

논문은 평가를 **지식 추출(extraction) · 이해(understanding) · 추론(reasoning)** 셋으로 나눈다. 여섯 데이터셋이 이 축에 배치된다.

---

# 여섯 개 데이터셋

| 데이터셋 | 정식 명칭                         | 형식    | 규모      | 무엇을 재는가                         |
| -------- | --------------------------------- | ------- | --------- | ------------------------------------- |
| **MAET** | Mitre Attack Extraction Task      | 객관식  | **2,036** | ATT&CK 기반 ICS 공격 패턴·완화 지식   |
| **CWET** | Common Weakness Extraction Task   | 객관식  | —         | CWE-1358 기반 ICS 약점 이해           |
| **KCV**  | Knowledge test on Common Vulns    | 참/거짓 | **466**   | 2024년 공개 CVE 설명 이해 (문맥 제공) |
| **VOOD** | Vulnerability Out-of-Distribution | 참/거짓 | **466**   | **정보 부족을 인지하는가**            |
| **RERT** | Risk Evaluation Reasoning Task    | 서술    | **1,000** | CISA 권고문 → 위험 요약 합성          |
| **CPST** | CVSS Problem Solving Task         | 계산    | **100**   | CVSS v3.1 점수 산출                   |

형식이 넷(객관식·참/거짓·서술·계산)으로 섞여 있다는 점이 10·11편과의 큰 차이다. 단일 형식의 취약성 — 선택지 순서 민감도 같은 — 을 구조적으로 완화한다.

## MAET·CWET — 표준 기반 지식

MITRE ATT&CK의 ICS 매트릭스와 CWE-1358(ICS 관련 약점 뷰)에서 문항을 구성한다. 10·11편처럼 LLM에게 문항을 지어내게 하는 대신 **구조화된 표준에서 직접 만든다.**

이것이 10편에서 지적한 순환성 문제를 상당히 줄인다. 20편 [SecKnowledge](/blog/2026/secknowledge-cyberpal/)가 학습 데이터 쪽에서 같은 자산(ATT&CK, CWE)을 쓰는 것과 대칭이다 — 한쪽은 평가 문항으로, 한쪽은 인스트럭션으로 번역한다.

## KCV — 문맥이 주어진 이해

**2024년에 공개된 CVE** 설명을 문맥으로 주고 참/거짓을 묻는다. 연도를 명시한 것이 중요하다. 최신 CVE를 쓰면 오염 위험이 줄지만, 동시에 벤치마크가 빠르게 낡는다. 16편 [벤치마크를 어떻게 속이는가](/blog/2026/security-benchmark-pitfalls/)에서 다룰 **시간적 노후화**가 설계에 내장된 셈이다.

## VOOD — 이 벤치마크의 핵심

같은 466문항 규모로, **답할 근거가 없는 상황**을 준다. 모델이 그것을 인지하고 판단을 유보하는지 본다.

$$\text{VOOD 정답} = \text{"주어진 정보로는 판단할 수 없다"를 선택하는 것}$$

이 축이 왜 다른 벤치마크에 없는지 생각해보면, 객관식 정확도라는 지표 자체가 **항상 답하는 것**을 전제하기 때문이다. 모델에게 "모른다"는 선택지를 주고 그것을 정답으로 채점하는 설계는 드물다.

7편 [CyberSecEval](/blog/2026/cyberseceval/)의 **FRR(false refusal rate)** 과 짝을 이룬다는 점도 흥미롭다. FRR은 **과잉 거절**을 재고, VOOD는 **거절해야 할 때 거절하는가**를 잰다. 두 축을 함께 봐야 거절 행동을 제대로 평가할 수 있다.

## RERT·CPST — 추론과 계산

RERT는 CISA 권고문을 읽고 위험 요약을 **생성**한다. 1,000문항으로 여섯 중 두 번째로 크고, 유일한 서술형이다.

CPST는 CVSS v3.1 점수를 **계산**한다. 100문항뿐이지만 성격이 독특하다 — 정답이 결정론적으로 정해지는 유일한 과제다. 8편 [CTIBench](/blog/2026/ctibench/)의 CTI-VSP가 같은 능력을 MAD(평균 절대 편차)로 재는데, 같은 연구실에서 나온 만큼 접근이 이어져 있다.

---

# Experiments

7종의 최신 모델을 평가했다.

| 지표        | ChatGPT-4 | ChatGPT-3.5 |
| ----------- | --------- | ----------- |
| MAET 정확도 | **88.6%** | —           |
| KCV 정확도  | **87.6%** | —           |
| VOOD 탐지   | **87.9%** | **8.4%**    |

ChatGPT-4가 네 개 지표에서 최고를 기록했다.

## 8.4%를 어떻게 읽을 것인가

GPT-3.5의 VOOD 8.4%는 "가끔 틀린다"가 아니다. **거의 항상 근거 없이 답했다**는 뜻이다.

같은 모델이 10편 CyberMetric에서는 준수한 점수를 냈을 것이다. 즉 **지식은 있는데 자기 지식의 경계를 모른다.** 이 두 능력이 분리된다는 것이 SECURE의 발견이고, 지식 정확도만 보는 벤치마크로는 절대 드러나지 않는다.

논문이 우려로 지목한 것도 이것이다 — LLM의 **환각과 진실성 결여**가 보안 자문 응용의 신뢰를 무너뜨린다.

## 왜 이것이 ICS에서 특히 중요한가

앞서 본 대로 ICS는 패치를 즉시 못 한다. 그래서 자문의 결론이 "이 취약점은 우리 환경에서 악용 가능성이 낮으니 다음 정기 점검까지 감수한다"처럼 **판단**의 형태를 띤다.

이 판단이 근거 없는 확신 위에 서 있으면, 설비가 몇 달간 노출된다. "정보가 부족합니다"라고 말하는 모델이 오답을 자신 있게 말하는 모델보다 낫다.

---

# 분석 — 4부 세 벤치마크의 종합

| 축            | CyberMetric (10편) | SecEval (11편)        | **SECURE (12편)**           |
| ------------- | ------------------ | --------------------- | --------------------------- |
| 대상 지식     | 보안 관리자형      | 개발자·연구자형       | **ICS 실무형**              |
| 규모          | 10,000             | 2,000+                | 6개 데이터셋 (최대 2,036)   |
| 문항 출처     | LLM 생성 (RAG)     | LLM 생성 (교재 시드)  | **표준 문서에서 직접 구성** |
| 형식          | 4지선다 단일       | 객관식 단일           | **4종 혼합**                |
| 순환성 위험   | 있음               | **높음** (GPT-4 생성) | **낮음**                    |
| 거절·불확실성 | 없음               | 없음                  | **VOOD**                    |
| 문서화        | 충실               | **부족**              | 충실                        |

셋 중 SECURE가 방법론적으로 가장 견고하다. 문항을 LLM에게 짓게 하지 않았고, 형식을 섞었고, 거절 축을 넣었다. 대신 **범위가 좁다** — ICS에 특화되어 있어 범용 보안 지식 평가에는 쓰기 어렵다.

6편 [CAIBench](/blog/2026/caibench/)가 CyberMetric과 SecEval은 통합하면서 SECURE는 통합하지 않은 것도 이 범위 문제로 읽힌다. 메타 벤치마크는 범용성을 요구한다.

---

# 한계

- **ICS 한정**이라 일반화가 어렵다. 여기서의 점수가 일반 IT 환경 자문 능력을 말해주지는 않는다.
- **CWET의 문항 수가 명시되지 않았다.** 여섯 중 유일하게 규모가 불분명하다.
- **KCV가 2024년 CVE 기반**이라 시점 의존적이다. 지금 돌리면 그 CVE들은 이미 널리 알려져 있어, 이해가 아니라 회상으로 풀릴 수 있다.
- **VOOD의 466문항이 어떻게 구성됐는지**가 이 벤치마크의 핵심인 만큼 더 자세한 공개가 필요하다. "정보 부족" 상황을 어떻게 만들었느냐에 따라 8.4% vs 87.9%의 해석이 달라진다.
- RERT는 서술형이라 채점에 판정기가 개입한다. 9편 [SecBench](/blog/2026/secbench/)의 SAQ 채점과 같은 분산 문제를 안는다.

---

# Conclusion

SECURE는 4부의 세 벤치마크 중 방법론적으로 가장 단단하고 범위는 가장 좁다. 표준 문서에서 문항을 직접 구성해 순환성을 줄였고, 네 가지 형식을 섞어 단일 형식의 취약성을 피했으며, 무엇보다 **거절 능력을 독립 축으로 세웠다.**

VOOD의 8.4% 대 87.9%는 이 시리즈에서 기억해야 할 숫자다. **지식의 양과 지식의 경계 인식은 다른 능력이고, 후자는 거의 측정되지 않는다.** 보안 자문에서는 후자가 더 중요할 수 있다.

4부를 여기서 마친다. 세 편이 각각 관리자형·개발자형·ICS형 지식을 덮었고, 공통적으로 같은 한계를 드러냈다 — **객관식 점수는 실전 능력을 예측하지 못한다.** 6편 CAIBench가 정량화한 지식 70~~89% 대 실전 20~~40%의 간극이 그 증거다.

5부는 실전 쪽으로 넘어간다. 2부(3~5편)에서 이미 자율 공격 벤치마크 셋을 봤지만, 그것들은 모두 **작았다.** 40과제, 수십 개 CVE 규모다. 13편 [NYU CTF Bench](/blog/2026/nyu-ctf-bench/)부터 규모를 키운 실행형 벤치마크 셋을 본다. 그리고 15편 [CyberGym](/blog/2026/cybergym/)에서는 벤치마크를 돌리는 것만으로 **제로데이가 쏟아지는** 상황을 마주한다.

---

# 참고 문헌

- Bhusal et al., 2024. [SECURE: Benchmarking Large Language Models for Cybersecurity Advisory](https://arxiv.org/abs/2405.20441). Rochester Institute of Technology.
- Alam, Bhusal, Nguyen, Rastogi, 2024. [CTIBench](https://arxiv.org/abs/2406.07599). NeurIPS 2024. — 같은 연구실, CVSS 예측 과제가 이어진다.
- [CWE-1358: Weaknesses in SEI ETF Categories of Security Vulnerabilities in ICS](https://cwe.mitre.org/data/definitions/1358.html) — CWET의 근거.
- [MITRE ATT&CK for ICS](https://attack.mitre.org/matrices/ics/) — MAET의 근거.
- [CISA Advisories](https://www.cisa.gov/news-events/cybersecurity-advisories) — RERT의 원문 출처.

---

# 사이버 보안 LLM 시리즈

이 글은 사이버 보안 LLM 시리즈의 열두 번째 글이다.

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
  <li><strong>(현재 글)</strong> SECURE (2024) — ICS 특화, 모른다고 말할 수 있는가</li>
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
  <li><a href="/blog/2026/secure-instruct/">Secure-Instruct (2025)</a> — 안전한 코드를 합성해서 가르치기</li>
</ol>

**11부. 데이터 윤리**

<ol start="28">
  <li><a href="/blog/2026/cai-dataset-ethics/">CAI Dataset (2026)</a> — 23만 세션과 데이터 윤리</li>
</ol>

본 시리즈는 28편으로 구성된다.
