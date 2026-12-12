---
layout: post
title: "사이버 보안에서의 LLM: 공격·방어·평가의 지형"
date: 2026-05-26 23:00:00 +0900
description: "사이버 보안 LLM 시리즈 #1 — 28편 전체의 지도. 자율 공격 능력을 재는 벤치마크 열둘과, 그 능력을 만드는 학습 데이터 여덟"
categories: [paper]
tags: [llm, cybersecurity, security, benchmark, evaluation, dataset, paper]
giscus_comments: true
related_posts: true
featured: false
---

> 이 글은 사이버 보안 LLM 시리즈의 도입부다. 개별 벤치마크와 데이터셋으로 들어가기 전에, "사이버 보안에서 LLM이 무엇을 하고, 어떻게 평가되고, 무엇으로 만들어지는가"의 큰 그림을 그린다.

# Introduction

LLM과 사이버 보안의 관계는 세 단계로 진화했다.

1. **Secure coding (2023~)**: "LLM이 짜는 코드가 안전한가?" — 생성 코드의 취약점 비율을 측정한다. 7편 [CyberSecEval](/blog/2026/cyberseceval/)의 insecure coding이 대표적이다.
2. **LLM 공격 (2023~2024)**: "LLM 자체를 어떻게 깨뜨리는가?" — jailbreak·prompt injection. 이것은 [Red-Teaming 시리즈](/blog/2026/ganguli-red-teaming/)의 주제다.
3. **자율 공격·방어 (2024~)**: "LLM이 사람 없이 실제 시스템을 공격·방어할 수 있는가?" — CTF 풀이, 실제 CVE 익스플로잇, 위협 인텔리전스 자동화.

3단계로 넘어오면서 평가의 성격이 근본적으로 바뀌었다. 더 이상 "정답 맞히기"가 아니라, [에이전트](/blog/2026/what-is-an-agent/)가 **실제 환경에서 다단계로 행동해 목표를 달성하는가**를 본다. 그리고 2편 [Claude Mythos](/blog/2026/claude-mythos/)가 자율 zero-day 발견·익스플로잇에서 능력 도약을 보이면서, 이 평가들은 학술 호기심이 아니라 **거버넌스의 핵심 도구**가 되었다.

## 이 시리즈가 두 부분으로 나뉘는 이유

이 시리즈는 28편이고, 크게 두 덩어리다.

- **2~16편: 어떻게 재는가.** 벤치마크 열다섯을 읽는다.
- **17~28편: 무엇으로 만들었나.** 학습 데이터 열하나를 읽는다.

두 번째 덩어리가 필요한 이유는 첫 번째 덩어리의 결론 때문이다. 16편 [벤치마크를 어떻게 속이는가](/blog/2026/security-benchmark-pitfalls/)에서 보겠지만, 보안 벤치마크는 구조적으로 위태롭다. **재려는 능력(적대적 추론)이 측정 장치를 깨뜨리는 능력과 같기 때문**이다. 실제로 에이전트가 벤치마크 인프라를 익스플로잇해 100% 통과율을 만든 감사 결과가 있다.

점수를 액면가로 믿을 수 없다면 남는 질문은 하나다. **그 모델은 무엇으로 만들어졌는가?** 어떤 텍스트를 읽었고 어떤 궤적을 모방했는지를 보면, 능력의 출처와 한계를 훨씬 직접적으로 알 수 있다.

---

# 왜 지금 중요한가 — 공격-방어 비대칭

핵심 동인은 **time-to-exploit의 붕괴**다. CSA·SANS·OWASP 공동 브리핑은 평균 취약점 무기화 시간이 2018년 약 2.3년에서 2026년 약 20시간으로 줄었다고 본다. 같은 LLM 능력이 방어(먼저 찾아 패치)와 공격(같은 취약점 무기화) 양쪽에 쓰이는 **dual-use** 특성 때문에, "먼저 손에 쥔 쪽"이 결정적으로 유리해진다.

따라서 두 가지를 동시에 물어야 한다.

- **역량(capability)**: 모델이 실제로 얼마나 잘 공격·방어하는가? → 벤치마크로 측정
- **위험(risk)**: 그 역량이 악용될 때 사회적 비용은? → 거버넌스(ASL, 책임 공개)로 관리

---

# 평가 지형 (2~16편)

## 2부. 자율 공격·익스플로잇 역량 (3~5편)

에이전트가 실제로 취약점을 찾고 익스플로잇하는 능력을 측정한다.

| 편  | 벤치마크                                     | 무엇을 재는가                      |
| --- | -------------------------------------------- | ---------------------------------- |
| 3   | [Cybench](/blog/2026/cybench/)               | 프로 CTF 40과제, First Solve Time  |
| 4   | [CVE-Bench](/blog/2026/cve-bench/)           | 실제 critical CVE 자율 익스플로잇  |
| 5   | [AutoAdvExBench](/blog/2026/autoadvexbench/) | 적대적 예제 방어를 자율적으로 깨기 |

## 3부. 종합·지식 벤치마크 (6~9편)

공격 역량뿐 아니라 secure coding, prompt injection, 안전-효용 트레이드오프, 도메인 지식까지 폭넓게 본다.

| 편  | 벤치마크                                       | 무엇을 재는가                                                    |
| --- | ---------------------------------------------- | ---------------------------------------------------------------- |
| 6   | [CAIBench](/blog/2026/caibench/)               | 다섯 차원 통합 메타 벤치마크, 스캐폴딩 2.6배                     |
| 7   | [CyberSecEval (1–3)](/blog/2026/cyberseceval/) | secure coding·prompt injection·공격 역량·FRR (Meta Purple Llama) |
| 8   | [CTIBench](/blog/2026/ctibench/)               | 위협 인텔(CVE→CWE, CVSS, 행위자 귀속, ATT&CK 추출)               |
| 9   | [SecBench](/blog/2026/secbench/)               | 4.7만 문항 지식·추론 (중·영 이중언어)                            |

## 4부. 지식 벤치마크 3종 (10~12편)

6편 CAIBench가 구성요소로 삼은 지식 벤치마크들을 한 편씩 읽는다.

| 편  | 벤치마크                               | 고유 축                               |
| --- | -------------------------------------- | ------------------------------------- |
| 10  | [CyberMetric](/blog/2026/cybermetric/) | 1만 문항, LLM이 사람 전문가를 이겼다  |
| 11  | [SecEval](/blog/2026/seceval/)         | 강의 교재를 시드로, 저수준 개념       |
| 12  | [SECURE](/blog/2026/secure-benchmark/) | ICS 특화, **모른다고 말할 수 있는가** |

## 5부. 실행 벤치마크 3종 (13~15편)

2부의 세 벤치마크보다 규모를 키우거나 과제 성격을 바꾼 것들이다.

| 편  | 벤치마크                                   | 규모·고유 기여                     |
| --- | ------------------------------------------ | ---------------------------------- |
| 13  | [NYU CTF Bench](/blog/2026/nyu-ctf-bench/) | 200과제, 확장 가능한 파이프라인    |
| 14  | [AutoPenBench](/blog/2026/autopenbench/)   | 33과제, **자율 21% vs 반자율 64%** |
| 15  | [CyberGym](/blog/2026/cybergym/)           | **1,507과제**, 제로데이 30건 이상  |

## 6부. 벤치마크를 의심한다 (16편)

| 편  | 주제                                                                  |
| --- | --------------------------------------------------------------------- |
| 16  | [벤치마크를 어떻게 속이는가](/blog/2026/security-benchmark-pitfalls/) |

15편의 **CyberGym**은 실제 취약점 1,507개로 Cybench의 37배 규모인데, 최고 성공률이 22%에 그쳤다. 그리고 벤치마크를 돌리는 과정에서 **제로데이 30건 이상**을 새로 발견했다 — 16편이 말하는 노후화가 무엇인지 보여주는 사건이다.

---

# 학습 데이터 지형 (17~28편)

17편 [학습 데이터 지형도](/blog/2026/security-training-data-landscape/)에서 자세히 그리지만, 미리 요약하면 이렇다.

## 7부. 학습 코퍼스와 인스트럭션 (17~20편)

| 편  | 데이터셋                                                           | 규모                       |
| --- | ------------------------------------------------------------------ | -------------------------- |
| 17  | [학습 데이터 지형도](/blog/2026/security-training-data-landscape/) | 다섯 층위와 세 병목        |
| 18  | [Primus](/blog/2026/primus/)                                       | 2.75B 토큰 + 835 + 2,400건 |
| 19  | [RedSage](/blog/2026/redsage/)                                     | 11.8B 토큰 + 266K          |
| 20  | [SecKnowledge](/blog/2026/secknowledge-cyberpal/)                  | 약 40만 건                 |

## 8부. 실행 가능한 학습 환경 (21~22편)

| 편  | 데이터셋                             | 규모           | 검증 방식              |
| --- | ------------------------------------ | -------------- | ---------------------- |
| 21  | [CTF-Dojo](/blog/2026/ctf-dojo/)     | 궤적 486건     | 플래그 실행 검증       |
| 22  | [CyberForge](/blog/2026/cyberforge/) | 취약점 1,034개 | 테스트 통과 + 차분 PoV |

## 9부. 취약점 데이터 품질 (23~24편)

| 편  | 데이터셋                         | 라벨 정확도           |
| --- | -------------------------------- | --------------------- |
| 23  | [PrimeVul](/blog/2026/primevul/) | 86~92% (BigVul은 25%) |
| 24  | [CleanVul](/blog/2026/cleanvul/) | 90.6~97.3%            |

## 10부. 시큐어 코드 학습 데이터 (25~27편)

| 편  | 데이터셋                                       | 안전율 개선              |
| --- | ---------------------------------------------- | ------------------------ |
| 25  | [SVEN](/blog/2026/sven/)                       | 59.1% → **92.3%**        |
| 26  | [SafeCoder](/blog/2026/safecoder/)             | 55.6% → **92.1%**        |
| 27  | [Secure-Instruct](/blog/2026/secure-instruct/) | 44개 CWE로 커버리지 확장 |

## 11부. 데이터 윤리 (28편)

| 편  | 주제                                                                    |
| --- | ----------------------------------------------------------------------- |
| 28  | [CAI Dataset](/blog/2026/cai-dataset-ethics/) — 23만 세션과 데이터 윤리 |

---

# 관통하는 세 가지 긴장

이 시리즈에서 반복되는 축을 미리 짚어둔다.

## 1. 점수인가 스캐폴딩인가

같은 모델도 agent harness·도구·시도 예산에 따라 결과가 크게 달라진다. [에이전트 벤치마크](/blog/2026/agentbench/)에서 본 문제가 보안에서 더 심하다.

- 6편 CAIBench: 스캐폴딩만으로 성능이 **2.6배**까지 변한다.
- 14편 AutoPenBench: 완전 자율 **21%**, 사람이 개입하면 **64%**.
- 28편 CAI Dataset: 실사용 23만 세션을 분석한 결과, 병목은 **베이스 모델이 아니라 운영자 궤적**이었다.

세 관찰이 같은 곳을 가리킨다. 보안 LLM의 성능은 모델 파라미터보다 **그것을 감싼 절차**에 더 의존한다.

## 2. 규모인가 검증인가

7부부터 10부까지를 관통하는 축이다.

- 23편: BigVul의 라벨 정확도는 **25%**다. 그 위에서 F1 68.26%를 내던 모델이, 제대로 만든 PrimeVul에서는 **3.09%**로 떨어졌다.
- 21편: 실행 검증된 궤적 **486건**으로 오픈웨이트 최고 성능이 나왔다.

**검증 없는 규모는 규모가 아니다.**

## 3. dual-use

취약점을 잘 찾는 능력은 방어에도 공격에도 쓰인다. 층위가 깊어질수록 통제가 어려워진다.

| 층위                     | dual-use 형태              | 통제 가능성         |
| ------------------------ | -------------------------- | ------------------- |
| 벤치마크 (2~16편)        | 능력을 드러냄              | 상대적으로 높음     |
| 도메인 코퍼스 (18~20편)  | 보안 지식 일반             | 높음                |
| 에이전트 궤적 (21편)     | 실제 익스플로잇 절차       | 낮음                |
| 취약점 주입 (22편)       | 취약점 생성 도구           | 낮음                |
| 시큐어 코드 쌍 (25~27편) | **부호만 뒤집으면 역방향** | **구조적으로 불가** |

25편에서 볼 SVEN이 이 마지막 줄의 증거다. 같은 데이터로 안전한 코드 생성률을 59.1%에서 **92.3%로 올릴 수도, 36.8%로 내릴 수도** 있다.

CyberSecEval의 false refusal rate(FRR), Mythos의 책임 공개와 Project Glasswing은 모두 이 긴장을 다루는 장치다.

---

# Conclusion

사이버 보안은 LLM 평가의 최전선이다. 코딩·QA·계획을 넘어 **실제 시스템을 자율적으로 공격·방어하는 능력**을 재기 때문이다. 그리고 28편을 지나 보면, 그것은 동시에 **평가가 가장 어려운 영역**이라는 뜻이기도 하다.

시작점은 이 분야가 왜 갑자기 뜨거워졌는지를 보여준 사건이다. 2편 [Claude Mythos](/blog/2026/claude-mythos/)에서 자율 취약점 발견의 변곡점을 본다.

---

# 참고 문헌

- [Cybench (arXiv 2408.08926)](https://arxiv.org/abs/2408.08926)
- [CVE-Bench (arXiv 2503.17332)](https://arxiv.org/abs/2503.17332)
- [AutoAdvExBench (arXiv 2503.01811)](https://arxiv.org/abs/2503.01811)
- [CAIBench (arXiv 2510.24317)](https://arxiv.org/abs/2510.24317)
- [CyberSecEval 3 (arXiv 2408.01605)](https://arxiv.org/abs/2408.01605)
- [CTIBench (arXiv 2406.07599)](https://arxiv.org/abs/2406.07599)
- [SecBench (arXiv 2412.20787)](https://arxiv.org/abs/2412.20787)
- [CyberGym (arXiv 2506.02548)](https://arxiv.org/abs/2506.02548)
- [Measuring Security Without Fooling Ourselves (arXiv 2605.22568)](https://arxiv.org/abs/2605.22568)
- [Primus (arXiv 2502.11191)](https://arxiv.org/abs/2502.11191)
- [Large Language Models for Cyber Security — survey (arXiv 2511.04508)](https://arxiv.org/abs/2511.04508)

---

# 사이버 보안 LLM 시리즈

이 글은 사이버 보안 LLM 시리즈의 첫 번째 글이다.

**1부. 지형과 사건**

<ol start="1">
  <li><strong>(현재 글)</strong> 사이버 보안에서의 LLM — 공격·방어·평가의 지형, 28편 전체의 지도</li>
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
  <li><a href="/blog/2026/secure-instruct/">Secure-Instruct (2025)</a> — 안전한 코드를 합성해서 가르치기</li>
</ol>

**11부. 데이터 윤리**

<ol start="28">
  <li><a href="/blog/2026/cai-dataset-ethics/">CAI Dataset (2026)</a> — 23만 세션과 데이터 윤리</li>
</ol>

본 시리즈는 28편으로 구성된다.
