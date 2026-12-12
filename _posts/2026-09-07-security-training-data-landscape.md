---
layout: post
title: "사이버 보안 LLM 학습 데이터 지형도"
date: 2026-09-07 13:00:00 +0900
description: "사이버 보안 LLM 시리즈 #17 — 벤치마크는 넘치는데 학습 데이터는 왜 이렇게 적은가. 다섯 층위의 지도와 세 개의 병목"
categories: [paper]
tags: [llm, cybersecurity, security, dataset, pretraining, instruction-tuning, paper]
giscus_comments: true
related_posts: true
featured: false
---

> 이 글은 사이버 보안 LLM 시리즈 7부의 도입부다. 6부까지는 **평가**를 다뤘다. 여기서부터는 **무엇으로 만들었는가**를 다룬다. 개별 데이터셋(18~28편)으로 들어가기 전에 전체 지도를 그린다.

# Introduction

1부부터 6부까지 벤치마크를 열다섯 개 읽었다. 그리고 16편 [벤치마크를 어떻게 속이는가](/blog/2026/security-benchmark-pitfalls/)에서 그 숫자들이 왜 흔들리는지를 봤다 — 채점기가 뚫리고, 과제가 낡고, 스캐폴딩에 따라 몇 배씩 달라진다.

평가를 믿기 어려울 때 남는 방법은 하나다. **입력을 본다.** 모델이 어떤 텍스트를 읽었고, 어떤 지시를 따르도록 학습했고, 어떤 궤적을 모방했는지를 보면 능력의 출처와 한계를 훨씬 직접적으로 알 수 있다. 어떤 코퍼스에 ICS 프로토콜 문서가 한 줄도 없다면, 그 모델이 ICS 벤치마크에서 잘하는 것은 이상한 일이다.

그런데 이 축에는 이상한 비대칭이 있다.

> **벤치마크는 넘치는데 학습 데이터는 거의 없다.**

이 시리즈가 다룬 벤치마크만 열둘이고, CAIBench가 통합한 것까지 세면 더 많다. 반면 사이버 보안 LLM 학습용으로 **공개된** 대규모 코퍼스는 손에 꼽는다. 그중 가장 큰 축에 드는 [Primus](/blog/2026/primus/)가 계속사전학습용 **2.75B 토큰**인데, 이것은 범용 LLM 사전학습 코퍼스가 수조 토큰 단위인 것과 비교하면 **1,000분의 1 규모**다.

이 편은 그 지형을 다섯 층위로 정리하고, 왜 이렇게 비었는지 세 가지 병목으로 설명한다.

---

# 다섯 층위

학습 파이프라인의 단계에 따라 필요한 데이터의 성격이 다르다. 사이버 보안 영역에서는 다음 다섯 층으로 나뉜다.

| 층위                 | 무엇을 가르치나                | 대표 데이터셋                     | 규모                    | 다루는 편        |
| -------------------- | ------------------------------ | --------------------------------- | ----------------------- | ---------------- |
| ① 계속사전학습(CPT)  | 도메인 어휘·개념·문서 감각     | Primus, RedSage                   | 2.75B / 11.8B 토큰      | 18, 19편         |
| ② 인스트럭션 튜닝    | 보안 과제 지시를 따르는 법     | SecKnowledge, Primus-Instruct     | ~40만 / 835건           | 18, 20편         |
| ③ 추론 증류          | 단계적 보안 추론               | Primus-Reasoning                  | ~2,400건                | 18편             |
| ④ 에이전트 궤적      | 도구를 쓰며 목표를 달성하는 법 | CTF-Dojo, CyberForge, CAI Dataset | 486 / 1,034 / 230,935건 | 21, 22, 28편     |
| ⑤ 과제 특화 지도학습 | 취약점 판별·시큐어 코드 생성   | PrimeVul, CleanVul, SVEN          | 수천~수만 함수          | 23~~24, 25~~27편 |

층위마다 성격이 다르므로 병목도 다르다. ①은 **양**이 문제고, ⑤는 **라벨 정확도**가 문제고, ④는 **실행 환경**이 문제다.

## ① 계속사전학습 — 도메인 텍스트를 모은다

범용 모델에 보안 문서를 더 읽히는 단계다. 두 가지 방법이 있다.

- **전문가 큐레이션**: MITRE, 위키피디아, 보안 기업 블로그, 위협 인텔 보고서를 직접 모은다. 품질은 높지만 양이 안 나온다. Primus-Seed가 **190.9M 토큰**이다.
- **웹 크롤에서 필터링**: Common Crawl 같은 대규모 코퍼스에서 보안 문서만 골라낸다. 양은 나오지만 노이즈가 있다. Primus-FineWeb이 **2.57B 토큰**, RedSage가 **11.8B 토큰**이다.

두 방법의 비율이 곧 설계 선택이다. 18편과 19편에서 이 선택이 어떻게 갈리는지 본다.

## ② 인스트럭션 튜닝 — 지시를 따르게 만든다

"이 로그에서 의심스러운 항목을 찾아라", "이 CVE의 근본 원인 CWE는 무엇인가" 같은 지시-응답 쌍이다.

여기서 사이버 보안의 특이점이 나온다. **구조화된 지식베이스가 이미 존재한다.** MITRE ATT&CK, CWE, CAPEC, CVE, Sigma 규칙 — 모두 스키마가 정의된 공개 데이터다. 20편 [SecKnowledge](/blog/2026/secknowledge-cyberpal/)는 이 구조를 그대로 인스트럭션으로 번역하는 방법을 택했고, 그 결과가 이 층위에서 가장 큰 공개 데이터셋이다.

## ③ 추론 증류 — 강한 모델의 사고를 옮긴다

o1이나 R1 같은 추론 모델에게 보안 문제를 풀게 하고, 맞은 것만 골라 학습시킨다. 규모는 작지만(2,400건) 효과는 크다. 18편에서 볼 Primus의 CISSP 점수가 이 단계에서 **+15.8%** 뛴다.

## ④ 에이전트 궤적 — 도구를 쓰는 법

여기가 가장 어렵다. 궤적 데이터를 만들려면 **실행 가능한 환경**이 있어야 하고, 그 환경에서 성공/실패를 판정할 수 있어야 한다. [RL Reward 설계 시리즈의 환경이 곧 reward다](/blog/2026/environment-as-reward/) 편에서 다룬 문제가 그대로 보안 도메인에 나타난다.

세 가지 접근이 있다.

- **CTF 아카이브를 컨테이너로 복원한다** → 21편 [CTF-Dojo](/blog/2026/ctf-dojo/)
- **취약점을 인위적으로 주입해 환경을 찍어낸다** → 22편 [CyberForge](/blog/2026/cyberforge/)
- **실제 보안 실무자의 작업 로그를 수집한다** → 28편 [CAI Dataset](/blog/2026/cai-dataset-ethics/)

세 번째가 규모는 압도적이지만(23만 세션) 심각한 문제를 안고 있다. 28편의 주제다.

## ⑤ 과제 특화 지도학습

"이 함수는 취약한가"(취약점 탐지), "이 코드를 안전하게 써라"(시큐어 코드 생성)처럼 좁고 명확한 과제다. 데이터가 가장 오래됐고 가장 많이 쓰였는데, **가장 심하게 망가져 있다.** 23~24편의 주제다.

---

# 세 개의 병목

왜 이렇게 비었는가. 세 가지가 겹친다.

## 병목 1 — dual-use, 공개하면 무기가 된다

7편 [CyberSecEval](/blog/2026/cyberseceval/)에서 본 긴장이 학습 데이터 층위에서 더 날카롭다. 벤치마크는 "이 모델이 익스플로잇을 짤 수 있는가"를 묻는 문제집이지만, 학습 데이터는 **익스플로잇을 짜는 방법 그 자체**다.

그래서 조직들이 데이터를 공개하지 않는다. 2편 [Claude Mythos](/blog/2026/claude-mythos/)에서 본 프론티어 모델의 자율 취약점 발견 능력이 무엇으로 학습됐는지는 공개되어 있지 않다. 공개된 것들은 대체로 **방어 편향**되어 있다 — 위협 인텔, 지식 QA, 시큐어 코드.

이 편향은 평가에도 영향을 준다. 공개 데이터로 학습한 모델이 CTIBench에서는 잘하고 Cybench에서는 못하는 것이, 능력의 한계인지 데이터의 편향인지 구분되지 않는다.

## 병목 2 — 라벨이 비싸고, 자동 라벨은 틀린다

"이 함수가 취약한가"는 전문가가 판단해야 한다. 그래서 자동화가 시도됐다. 표준 방법은 이렇다.

> **취약점 수정 커밋(vulnerability-fixing commit)을 찾아서, 그 커밋이 바꾼 함수의 이전 버전을 "취약", 이후 버전을 "안전"으로 라벨한다.**

논리적으로 그럴듯하고, 대규모 자동화가 가능하다. 문제는 실제 커밋이 그렇게 깔끔하지 않다는 것이다. 취약점 수정과 함께 리팩터링, 테스트 추가, 오타 수정이 섞인 **tangled commit**이 대부분이다. 이 방법은 그 모든 변경을 취약점 관련으로 라벨한다.

결과는 23편 [PrimeVul](/blog/2026/primevul/)에서 자세히 보겠지만, 숫자만 미리 말하면 이렇다.

| 데이터셋   | 라벨 정확도 |
| ---------- | ----------- |
| BigVul     | **25.0%**   |
| CVEfixes   | 51.7%       |
| DiverseVul | 60.0%       |
| PrimeVul   | 86.0%       |
| SVEN       | 94.0%       |
| CleanVul   | 90.6%       |

가장 널리 쓰인 데이터셋의 라벨 네 개 중 세 개가 틀렸다는 뜻이다.

## 병목 3 — 실행 환경 없이는 궤적이 없다

에이전트를 학습시키려면 "행동 → 결과"의 궤적이 필요하고, 결과를 얻으려면 환경이 실행돼야 한다. 13~15편에서 봤듯 실행 가능한 보안 과제를 만드는 데는 사람 손이 많이 든다.

이 병목을 푸는 두 가지 발상이 17·22편이다. CTF-Dojo는 **이미 존재하는 CTF 아카이브를 자동으로 컨테이너화**하고, CyberForge는 **멀쩡한 코드에 취약점을 주입해서 없던 과제를 만든다.**

---

# 규모 감각 — 얼마나 작은가

| 데이터                   | 규모                    | 참고                        |
| ------------------------ | ----------------------- | --------------------------- |
| 범용 LLM 사전학습 코퍼스 | 수조(T) 토큰            | —                           |
| RedSage 보안 CPT         | 11.8B 토큰              | 범용의 약 0.1% 수준         |
| Primus 보안 CPT          | 2.75B 토큰              | Seed 190.9M + FineWeb 2.57B |
| SecKnowledge 인스트럭션  | 약 40만 건              | 공개 최대급                 |
| CAI Dataset 세션 로그    | 230,935 세션            | 단일 최대, 그러나 문제 있음 |
| CyberForge 검증된 취약점 | 1,034건 (80개 프로젝트) | 합성                        |
| CTF-Dojo 검증 궤적       | 486건                   | 658개 챌린지에서            |
| CleanVul 취약 함수       | 8,198건                 | 정제 후                     |

핵심은 마지막 세 줄이다. **에이전트 궤적과 취약점 라벨은 수백~수천 건 단위다.** 범용 코드 에이전트 학습에 쓰이는 데이터와 비교하면 극히 적다. 그런데도 21편에서 보듯 486건의 궤적으로 오픈웨이트 최고 성능이 나온다. **양이 아니라 검증 가능성이 관건**이라는 신호다.

---

# 7부~11부에서 다룰 것

| 편  | 주제                                                            | 핵심 질문                                     |
| --- | --------------------------------------------------------------- | --------------------------------------------- |
| 18  | [Primus](/blog/2026/primus/)                                    | 전 학습 단계를 한 컬렉션으로 덮을 수 있나     |
| 19  | [RedSage](/blog/2026/redsage/)                                  | 양을 4배로 늘리면 무엇이 달라지나             |
| 20  | [SecKnowledge / CyberPal.AI](/blog/2026/secknowledge-cyberpal/) | 구조화된 지식베이스를 인스트럭션으로 번역하기 |
| 21  | [CTF-Dojo](/blog/2026/ctf-dojo/)                                | 486건의 궤적으로 어디까지 가나                |
| 22  | [CyberForge](/blog/2026/cyberforge/)                            | 취약점을 만들어내도 되는가                    |
| 23  | [PrimeVul](/blog/2026/primevul/)                                | 왜 F1 68.26%가 3.09%가 되는가                 |
| 24  | [CleanVul](/blog/2026/cleanvul/)                                | LLM으로 라벨 노이즈를 걷어낼 수 있나          |
| 25  | [SVEN](/blog/2026/sven/)                                        | 같은 데이터로 92.3%도 36.8%도 만들 수 있다    |
| 26  | [SafeCoder](/blog/2026/safecoder/)                              | 인스트럭션 튜닝에 보안을 넣으면               |
| 27  | [Secure-Instruct](/blog/2026/secure-instruct/)                  | 안전한 코드를 합성해서 가르치기               |
| 28  | [CAI Dataset](/blog/2026/cai-dataset-ethics/)                   | 데이터를 만드는 행위 자체가 사고일 때         |

---

# Conclusion

사이버 보안 LLM의 학습 데이터는 벤치마크에 비해 압도적으로 적고, 그 이유는 게으름이 아니라 구조적이다. **dual-use 때문에 공개가 억제되고, 자동 라벨링이 실패하고, 실행 환경 구축에 사람 손이 든다.**

이 결핍이 1~6부에서 본 평가 문제와 맞물린다. 벤치마크 점수가 흔들리는데 학습 데이터마저 공개되지 않으면, 우리는 **모델의 보안 능력에 대해 사실상 아무것도 검증할 수 없는 상태**가 된다. 7부에서 볼 공개 데이터셋들의 가치는 성능 향상 폭보다 이 검증 가능성 쪽에 있다.

다음 편은 이 지형에서 첫 좌표를 찍은 작업이다. 18편 [Primus](/blog/2026/primus/)는 사전학습·인스트럭션·추론 증류를 **하나의 컬렉션으로 전부 덮은 첫 오픈소스 시도**이고, 각 단계가 어떤 벤치마크 점수를 얼마나 움직이는지를 분리해서 보여준다.

---

# 참고 문헌

- Yu et al., 2025. [Primus: A Pioneering Collection of Open-Source Datasets for Cybersecurity LLM Training](https://arxiv.org/abs/2502.11191). EMNLP 2025.
- Suryanto et al., 2026. [RedSage: A Cybersecurity Generalist LLM](https://arxiv.org/abs/2601.22159). ICLR 2026.
- Levi et al., 2024. [CyberPal.AI: Empowering LLMs with Expert-Driven Cybersecurity Instructions](https://arxiv.org/abs/2408.09304). IBM Research.
- Zhuo et al., 2025. [Training Language Model Agents to Find Vulnerabilities with CTF-Dojo](https://arxiv.org/abs/2508.18370).
- Lbath et al., 2026. [CyberForge: Verified Vulnerability Injection at Repository Level for Cybersecurity Agent Training](https://arxiv.org/abs/2608.06471).
- Mayoral-Vilches et al., 2026. [Cybersecurity AI (CAI) Dataset](https://arxiv.org/abs/2605.28146).
- Li et al., 2025. [CleanVul: Toward High-Quality Function-Level Vulnerability Datasets via LLM-Based Noise Reduction](https://arxiv.org/abs/2411.17274).
- Ding et al., 2025. [Vulnerability Detection with Code Language Models: How Far Are We?](https://arxiv.org/abs/2403.18624). ICSE 2025. (PrimeVul)

---

# 사이버 보안 LLM 시리즈

이 글은 사이버 보안 LLM 시리즈의 열일곱 번째 글이다.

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
  <li><strong>(현재 글)</strong> 학습 데이터 지형도 — 다섯 층위와 세 개의 병목</li>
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
