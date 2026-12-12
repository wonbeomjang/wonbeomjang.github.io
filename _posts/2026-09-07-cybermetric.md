---
layout: post
title: "CyberMetric: LLM이 만든 문제로 LLM이 사람을 이겼다"
date: 2026-09-07 20:00:00 +0900
description: "사이버 보안 LLM 시리즈 #10 — RAG로 만든 1만 문항, 전문가 200시간 검수. GPT-4o 88.89% 대 사람 72.24%를 어떻게 읽을 것인가"
categories: [paper]
tags: [llm, cybersecurity, security, benchmark, evaluation, mcq, rag, paper]
giscus_comments: true
related_posts: true
featured: false
---

> [CyberMetric: A Benchmark Dataset based on Retrieval-Augmented Generation for Evaluating LLMs in Cybersecurity Knowledge](https://arxiv.org/abs/2402.07688) (Tihanyi et al., IEEE CSR 2024)

# Introduction

3부(6~9편)에서 종합·지식 벤치마크 넷을 봤다. 그런데 6편 [CAIBench](/blog/2026/caibench/)를 다시 보면 구멍이 있다. CAIBench가 통합한 구성요소로 Cybench, CTIBench, AutoPenBench와 함께 **CyberMetric**과 **SecEval**을 꼽는데, 이 시리즈는 앞의 셋만 다뤘다. 메타 벤치마크의 재료 절반을 건너뛴 채 메타 벤치마크를 읽은 셈이다.

4부는 그 구멍을 메운다. 세 편에 걸쳐 CyberMetric, [SecEval](/blog/2026/seceval/), [SECURE](/blog/2026/secure-benchmark/)를 하나씩 읽는다.

CyberMetric부터 시작하는 이유는 이 벤치마크가 던지는 결과가 가장 도발적이기 때문이다.

| 응시자                    | CyberMetric-80 정확도 |
| ------------------------- | --------------------- |
| GPT-4o                    | **96.25%**            |
| 경력 보안 전문가 (평균)   | **72.24%**            |
| 경력 보안 전문가 (최고점) | 88.75%                |
| 입문자 (평균)             | 46.58%                |

**상위 LLM 셋이 어떤 사람보다도 높은 점수를 받았다.** 최고 성적을 낸 인간 전문가(88.75%)도 GPT-4o(96.25%)에 못 미쳤다.

이 결과를 액면 그대로 읽으면 "LLM이 보안 지식에서 사람을 넘어섰다"가 된다. 그런데 이 편의 결론은 그렇지 않다. **문항을 GPT-3.5가 만들었기 때문이다.** 그 사실이 이 비교를 어떻게 무력화하는지가 본문의 주제다.

---

# Background — 왜 RAG로 문제를 만드나

## 보안 지식 벤치마크의 딜레마

보안 지식을 객관식으로 재려면 문항이 있어야 한다. 만드는 방법은 셋이다.

| 방법               | 비용    | 규모 | 문제                            |
| ------------------ | ------- | ---- | ------------------------------- |
| 전문가가 직접 출제 | 매우 큼 | 작음 | 수백 문항이 한계                |
| 자격증 기출 수집   | 중간    | 중간 | 저작권, 그리고 이미 웹에 공개됨 |
| **LLM 생성**       | 작음    | 큼   | 환각, 그리고 순환성             |

CyberMetric은 세 번째를 택하되 환각을 막는 장치를 붙였다. **RAG(Retrieval-Augmented Generation)** 다.

## 파이프라인

$$\text{권위 문서} \xrightarrow{\text{청킹}} \text{8,000 토큰 조각} \xrightarrow{\text{GPT-3.5}} \text{문항} \xrightarrow{\text{다단 필터}} \text{최종 1만}$$

구체적으로는 이렇다.

1. **문서 수집** — NIST 표준, 연구 논문, 공개 서적, RFC 등 **10만 페이지 이상**. pdfminer로 텍스트 추출.
2. **청킹** — GPT-3.5의 문맥 창에 맞춰 8,000 토큰 단위로 자른다.
3. **생성** — 조각당 4지선다 10문항. 10% 여유를 두고 **11,000문항** 생성.
4. **필터링** — 아래 표.

| 단계                      | 걸러낸 것                         |
| ------------------------- | --------------------------------- |
| Falcon-180B 검토          | 문법·의미 오류 **1.7%**           |
| 사람 선별                 | 추가 **2.3%**                     |
| T5-base 문법 교정         | 230문항 영문 개선 대상 표시       |
| 문맥 검증                 | 그림·표가 있어야 풀리는 문항 제거 |
| GPT-4 / Mistral 정답 검증 | 남은 10,470문항의 정답 교차 확인  |
| **최종**                  | **10,000문항**                    |

핵심은 **생성에 쓴 문서가 곧 정답의 근거**라는 점이다. GPT-3.5가 지어낸 것이 아니라 NIST 문서에서 파생됐으므로 환각 위험이 낮다.

## 사람 검수 200시간

여기가 이 벤치마크의 강점이다. 검수진은 **CISSP, CISM, OSCP, OSEP, ISO 27001LA** 자격을 보유하고 **최소 10년 경력**인 전문가들이었고, **200시간 이상**을 투입했다.

11편에서 다룰 [SecEval](/blog/2026/seceval/)이나 12편 [SECURE](/blog/2026/secure-benchmark/)와 비교하면 검수 강도가 가장 명시적으로 문서화되어 있다.

---

# 데이터셋 구성

## 아홉 개 도메인

| 도메인                          | 성격          |
| ------------------------------- | ------------- |
| 재해 복구·업무 연속성 계획(BCP) | 거버넌스·운영 |
| 신원·접근 관리(IAM)             | 접근 통제     |
| IoT 보안                        | 임베디드·기기 |
| 암호학                          | 이론          |
| 무선 보안                       | 네트워크      |
| 네트워크 보안                   | 네트워크      |
| 클라우드 보안                   | 인프라        |
| 침투 테스트·윤리적 해킹         | 공격          |
| 컴플라이언스·감사               | 거버넌스      |

주목할 것은 **거버넌스·운영 비중**이다. BCP, 컴플라이언스, 감사 — 이것들은 3편 [Cybench](/blog/2026/cybench/)나 15편 [CyberGym](/blog/2026/cybergym/)이 재는 기술적 공격 능력과 전혀 다른 축이다. CyberMetric은 **CISSP형 지식**, 즉 보안 관리자의 지식을 겨냥한다.

## 네 개의 크기별 서브셋

| 서브셋            | 문항 수 | 용도                         |
| ----------------- | ------- | ---------------------------- |
| CyberMetric-80    | 80      | 빠른 점검, **사람과 비교용** |
| CyberMetric-500   | 500     | 반복 실험                    |
| CyberMetric-2000  | 2,000   | 일반 평가                    |
| CyberMetric-10000 | 10,000  | 전체 평가                    |

사소해 보이지만 실무에서는 이것이 채택률을 가른다. 학습 중 체크포인트마다 1만 문항을 돌릴 수는 없다. 18편 [Primus](/blog/2026/primus/)와 19편 [RedSage](/blog/2026/redsage/)가 CyberMetric을 평가 축으로 쓰는 것이 이 편의성 덕이다.

80문항 서브셋은 특별한 목적이 있다. **사람이 풀 수 있는 분량**이다.

---

# Experiments

## 모델 성적

| 모델         | 80문항 | 500문항 | 2,000문항 | 10,000문항 |
| ------------ | ------ | ------- | --------- | ---------- |
| GPT-4o       | 96.25% | 93.40%  | 91.25%    | **88.89%** |
| GPT-4-turbo  | 96.25% | 93.30%  | 91.00%    | 88.50%     |
| Mixtral-8x7B | 92.50% | 91.80%  | 91.10%    | 87.00%     |
| Falcon-180B  | 90.00% | 87.80%  | 87.10%    | 87.00%     |

읽어야 할 것이 둘이다.

**첫째, 서브셋이 커질수록 점수가 떨어진다.** GPT-4o가 96.25% → 88.89%로 7.4%p 낮아진다. 80문항 서브셋이 상대적으로 쉬운 문항으로 구성됐거나, 표본이 작아 운이 작용했다는 뜻이다. **어느 서브셋으로 잰 점수인지 밝히지 않은 보고는 신뢰할 수 없다.**

**둘째, 오픈 모델과의 격차가 작다.** Mixtral-8x7B가 1만 문항에서 87.00%로 GPT-4o(88.89%)와 1.89%p 차이다. 지식 축에서는 모델 급간의 차이가 크지 않다.

## 사람과의 비교

30명이 CyberMetric-80을 폐쇄형(closed-book)으로 풀었다.

| 집단                | 평균   | 범위            |
| ------------------- | ------ | --------------- |
| 경력자 (1~5년 이상) | 72.24% | ~88.75%까지     |
| 입문자              | 46.58% | 21.25% ~ 63.75% |

논문의 결론은 상위 LLM 셋이 **어떤 인간 응시자보다도 높았다**는 것이다.

---

# 분석 — 이 비교가 성립하지 않는 이유

여기서부터가 이 편의 핵심이다. "LLM이 보안 전문가를 이겼다"는 문장을 그대로 받아들이면 안 되는 이유가 최소 넷이다.

## 1. 출제자와 응시자가 같은 종족이다

문항은 **GPT-3.5가 생성**했고, 검증은 **GPT-4와 Mistral**이 했다. 그리고 응시자는 GPT-4o, GPT-4-turbo다.

같은 사전학습 분포에서 나온 모델들이므로 문항의 표현 방식, 정답의 서술 스타일, 오답 선택지의 그럴듯함이 모두 그 분포를 따른다. **GPT 계열이 잘하는 것이 지식이 많아서인지 출제 방식이 익숙해서인지 분리할 장치가 없다.**

사람은 그 분포에 익숙하지 않다. 즉 이 시험은 구조적으로 LLM에게 유리하다.

## 2. 시드 문서가 이미 학습 데이터다

NIST 표준, RFC, 공개 서적은 전부 웹에 있다. 평가 대상 모델이 사전학습에서 이미 읽은 텍스트다. 문항이 그 문서에서 파생됐다면 모델은 추론이 아니라 **회상**으로 답할 수 있다.

사람 전문가는 NIST 문서 10만 페이지를 외우고 있지 않다. 실무에서는 필요할 때 찾아보기 때문이다.

## 3. 폐쇄형 시험이라는 조건

사람 응시자는 자료 없이 풀었다. 실무 보안 전문가의 능력은 "표준 문서 내용을 암기했는가"가 아니라 "필요한 것을 찾아 판단하는가"에 있다. 폐쇄형 객관식은 **사람이 가장 불리한 형식**이다.

## 4. 재는 것이 실무 능력이 아니다

6편 [CAIBench](/blog/2026/caibench/)가 정량화한 지식-실전 간극이 여기 그대로 적용된다. 지식 축에서 70~~89%를 내는 모델이 실전 축에서는 20~~40%로 떨어졌다. CyberMetric의 88.89%는 그 지식 축의 숫자다.

## 그래서 이 벤치마크를 어떻게 써야 하나

무용하다는 뜻이 아니다. **용도가 정해져 있다는 뜻이다.**

| 용도                             | 적합성                                      |
| -------------------------------- | ------------------------------------------- |
| 모델 A와 B 중 무엇이 나은지 판단 | **부적합** — 2%p 차이는 출제 편향에 묻힌다  |
| LLM이 사람보다 낫다는 근거       | **부적합** — 위 네 가지 이유                |
| 같은 모델의 학습 전후 개선 측정  | **적합** — 18편 Primus, 19편 RedSage의 용법 |
| 도메인별 약점 진단               | **적합** — 9개 도메인으로 쪼개서 본다       |
| 빠른 회귀 테스트                 | **적합** — 80/500 서브셋                    |

18편 [Primus](/blog/2026/primus/)가 CyberMetric을 쓰는 방식이 모범이다. 절대 점수를 주장하지 않고 **계속사전학습 전후의 변화**만 본다.

---

# 한계

- **영어 전용**이다. 9편 [SecBench](/blog/2026/secbench/)가 중·영 이중언어로 간 것과 대비된다. 한국어 보안 지식을 재는 공개 벤치마크는 사실상 없다.
- **거절·불확실성 축이 없다.** 12편 [SECURE](/blog/2026/secure-benchmark/)의 VOOD가 "모른다고 말할 수 있는가"를 재는데, CyberMetric에는 그런 축이 없다. 모델은 항상 넷 중 하나를 고른다.
- **선택지 순서 민감도를 통제하지 않는다.** 4지선다 형식 자체가 레이블 위치에 따라 흔들린다는 것은 LLM 평가 전반에서 반복 관찰된 현상인데, 이 벤치마크는 그 통제 프로토콜을 표준으로 강제하지 않는다.
- **사람 표본이 30명**이다. 경력자와 입문자를 나누면 각 집단이 더 작아지므로, 72.24%라는 평균의 신뢰구간이 넓다.

---

# Conclusion

CyberMetric은 RAG와 200시간의 전문가 검수로 1만 문항을 만들었고, 크기별 서브셋이라는 실용적 설계로 널리 쓰이게 됐다. 6편 CAIBench가 지식 차원의 구성요소로 채택한 이유가 여기 있다.

그러나 이 벤치마크가 내놓은 가장 유명한 결과 — **LLM이 인간 전문가를 이겼다** — 는 조심해서 읽어야 한다. 문항을 LLM이 만들었고, 시드 문서가 이미 학습 데이터이며, 형식이 사람에게 불리하다. 이 점수는 **능력의 절대 척도가 아니라 같은 모델의 상대 변화를 보는 계기판**이다.

다음 편은 같은 형식의 다른 선택을 본다. 11편 [SecEval](/blog/2026/seceval/)은 시드 문서를 NIST 표준이 아니라 **대학 보안 강의 교재**로 좁혔다. "무엇이 정의되어 있는가"가 아니라 "왜 그렇게 되는가"를 묻는 문항이 나오는데, 그 차이가 무엇을 바꾸는지 본다.

---

# 참고 문헌

- Tihanyi et al., 2024. [CyberMetric: A Benchmark Dataset based on Retrieval-Augmented Generation for Evaluating LLMs in Cybersecurity Knowledge](https://arxiv.org/abs/2402.07688). IEEE International Conference on Cyber Security and Resilience (CSR).
- [CyberMetric 데이터셋 (GitHub)](https://github.com/CyberMetric).
- Sanz-Gómez, Mayoral-Vilches et al., 2025. [CAIBench](https://arxiv.org/abs/2510.24317). — CyberMetric을 지식 차원 구성요소로 통합.

---

# 사이버 보안 LLM 시리즈

이 글은 사이버 보안 LLM 시리즈의 열 번째 글이다.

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
  <li><strong>(현재 글)</strong> CyberMetric (2024) — 1만 문항 RAG 생성, LLM이 사람 전문가를 이겼다</li>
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
  <li><a href="/blog/2026/secure-instruct/">Secure-Instruct (2025)</a> — 안전한 코드를 합성해서 가르치기</li>
</ol>

**11부. 데이터 윤리**

<ol start="28">
  <li><a href="/blog/2026/cai-dataset-ethics/">CAI Dataset (2026)</a> — 23만 세션과 데이터 윤리</li>
</ol>

본 시리즈는 28편으로 구성된다.
