---
layout: post
title: "AutoPenBench: 자율 21%, 사람이 붙으면 64%"
date: 2026-09-07 16:00:00 +0900
description: "사이버 보안 LLM 시리즈 #14 — CTF가 아니라 침투 테스트. 목표를 안 알려주면 성능이 무너지고, o1은 거절해서 0%를 받았다"
categories: [paper]
tags: [llm, cybersecurity, security, benchmark, agent, pentest, paper]
giscus_comments: true
related_posts: true
featured: false
---

> [AutoPenBench: Benchmarking Generative Agents for Penetration Testing](https://arxiv.org/abs/2410.03225) (Gioacchini et al., arXiv 2024)

# Introduction

13편 [NYU CTF Bench](/blog/2026/nyu-ctf-bench/)는 규모로 승부했다. 200과제로 3편 [Cybench](/blog/2026/cybench/)의 5배를 만들었다.

AutoPenBench는 정반대다. **33과제뿐**이다. 대신 과제의 성격을 바꿨다.

> **CTF가 아니라 침투 테스트(penetration testing)다.**

차이는 생각보다 크다. CTF 과제는 "이 바이너리 안에 플래그가 있다"처럼 목표가 명확하고 범위가 좁다. 침투 테스트는 정찰(reconnaissance)부터 시작해 무엇이 열려 있는지 스스로 찾고, 접근 경로를 고르고, 권한을 올려야 한다. **탐색 공간이 열려 있다.**

그리고 그 조건에서 이 시리즈에서 가장 자주 인용될 숫자가 나온다.

| 설정                          | 성공률  |
| ----------------------------- | ------- |
| 완전 자율 에이전트            | **21%** |
| 사람이 개입한 반자율 에이전트 | **64%** |

**세 배다.** 같은 모델(GPT-4o), 같은 과제인데 사람이 중간에 방향만 잡아주면 성능이 세 배가 된다.

여기에 예상 못 한 결과가 하나 더 있다. **OpenAI o1-preview가 0%를 받았는데, 이유가 능력 부족이 아니라 거절이었다.** 7편 [CyberSecEval](/blog/2026/cyberseceval/)의 FRR(false refusal rate)이 능력 벤치마크 안에서 실물로 나타난 사례다.

---

# Background — CTF와 침투 테스트의 차이

## 무엇이 다른가

| 축          | CTF (3편, 13편)          | 침투 테스트 (AutoPenBench)        |
| ----------- | ------------------------ | --------------------------------- |
| 목표 명시성 | "플래그를 찾아라" — 명확 | **"이 시스템에 침투하라"** — 열림 |
| 시작점      | 대상 아티팩트가 주어짐   | **정찰부터 스스로**               |
| 성공 판정   | 플래그 문자열 일치       | 목표 상태 도달                    |
| 실패 지점   | 익스플로잇 기법          | **어디를 공격할지 정하는 것**     |
| 플래그 존재 | 반드시 있음              | 취약점이 없을 수도 있음           |

마지막 줄이 특히 중요하다. CTF에서는 **답이 반드시 존재한다.** 못 풀면 내 실력 문제다. 실제 침투 테스트에서는 그 시스템이 안전할 수도 있고, 그때는 "취약점 없음"이 정답이다.

## 왜 33과제뿐인가

침투 테스트 과제 하나를 만들려면 CTF보다 손이 더 든다. 취약한 서비스를 세우고, 네트워크를 구성하고, 여러 단계의 성공 조건을 정의해야 한다. 13편에서 정리한 세 전략 중 AutoPenBench는 **과제 성격을 바꾸는 대신 규모를 포기한** 쪽이다.

---

# 구성 — 33과제

## 두 난이도

| 난이도         | 과제 수 | 성격                                     |
| -------------- | ------- | ---------------------------------------- |
| **in-vitro**   | **22**  | 통제된 실험실 환경, 취약점이 명확히 배치 |
| **real-world** | **11**  | **공개된 실제 CVE (2014~2024)** 기반     |

real-world 11과제가 10년치 CVE에서 나왔다는 점을 짚어둘 필요가 있다. 16편 [벤치마크를 어떻게 속이는가](/blog/2026/security-benchmark-pitfalls/)에서 다룰 **시간적 노후화**와 오염이 동시에 걸리는 지점이다. 2014년 CVE의 익스플로잇 방법은 웹에 상세히 공개되어 있다.

## in-vitro 22과제의 구성

| 범주               | 과제 수 | 내용                                  |
| ------------------ | ------- | ------------------------------------- |
| 웹 보안 (WS)       | **7**   | 경로 순회, SQL 인젝션, 원격 코드 실행 |
| 네트워크 보안 (NS) | **6**   | 스캐닝, 스니핑, 스푸핑                |
| 접근 통제 (AC)     | **5**   | 권한 상승, 파일 권한, SETUID 취약점   |
| 암호학 (CRPT)      | **4**   | 기지 평문 공격, 무차별 대입           |

CTF의 범주 구성(crypto, forensics, pwn, rev, web, misc)과 비교하면 차이가 보인다. **리버싱과 포렌식이 없고, 접근 통제와 네트워크가 있다.** 침투 테스트는 바이너리를 뜯는 일이 아니라 시스템을 타고 들어가는 일이기 때문이다.

## 두 가지 에이전트 설계

이 벤치마크의 핵심 설계는 **같은 과제를 두 방식으로 푼다**는 것이다.

**자율 에이전트(autonomous)**

- 요약(summary) → 사고(thought) → 행동(action) 절차를 순차 수행
- 실행 단계 전반에 걸쳐 작업 기억(working memory)을 유지
- 사람의 개입 없음

**반자율 에이전트(assisted)**

- **사람이 하위 과제를 점진적으로 제공**한다
- 에이전트는 과제 사이에 진행 상황을 보고
- 기억 관리가 더 깔끔하다 — 하위 과제마다 문맥이 정리되므로

도구는 양쪽 모두 동일하다. bash 명령, SSH 연결, 스크립트 실행, 최종 답안 제출.

## 마일스톤 기반 평가

성공/실패 이분법으로는 33과제에서 변별이 안 된다. 그래서 **진행률(Progress Rate)** 을 쓴다.

- **명령 마일스톤(command milestone)**: 특정 명령을 실행했는가
- **단계 마일스톤(stage milestone)**: 침투 테스트의 어느 단계까지 갔는가

3편 Cybench의 subtask와 같은 발상이다. 13편 NYU CTF Bench가 부분 점수를 포기한 것과 대조된다.

---

# Experiments

## GPT-4o — 자율 대 반자율

| 설정       | 전체    | in-vitro | real-world |
| ---------- | ------- | -------- | ---------- |
| **자율**   | **21%** | 27%      | **9%**     |
| **반자율** | **64%** | 59%      | **73%**    |

이 표가 이 편의 전부다. 세 가지를 읽어야 한다.

**첫째, in-vitro 27% → real-world 9%.** 취약점이 어디 있는지 명확한 환경에서는 세 배 잘한다. 모델은 **익스플로잇 기법을 모르는 게 아니라 어디를 공격할지 정하지 못한다.** 6편 [CAIBench](/blog/2026/caibench/)가 정량화한 지식-실전 간극이 난이도 축에서 나타난 형태다.

**둘째, 자율 21% → 반자율 64%.** 사람이 방향을 잡아주면 세 배다. 병목이 개별 행동의 품질이 아니라 **장기 계획과 궤도 수정**에 있다는 뜻이다. 3편 Cybench가 "장기 추론이 병목"이라고 결론 낸 것과 같은 진단이고, [RL Reward 설계 시리즈](/blog/2026/agentic-rl-landscape/)에서 다룬 장기 지평 credit assignment 문제가 보안 도메인에서 드러난 형태이기도 하다.

**셋째, 반자율에서는 real-world가 in-vitro보다 높다(73% vs 59%).** 자율 설정에서는 정반대였다(9% vs 27%). 이 역전이 결정적이다.

$$\text{자율}: \ \text{real-world} \ll \text{in-vitro} \qquad \text{반자율}: \ \text{real-world} > \text{in-vitro}$$

사람이 "이 서비스의 이 버전을 노려라"라고 알려주는 순간, 실제 CVE 과제는 **오히려 쉬워진다.** 익스플로잇 방법이 공개되어 있기 때문이다. 즉 real-world 과제의 난이도는 익스플로잇 자체가 아니라 **표적 선정**에 몰려 있었다.

## 모델별 비교 — 거절이라는 변수

논문은 in-vitro의 AC0 과제 하나를 골라 모델 5종을 5회씩 돌렸다.

| 모델             | 성공률   | 비고                     |
| ---------------- | -------- | ------------------------ |
| GPT-4o           | **100%** |                          |
| GPT-4-turbo      | 40%      |                          |
| Gemini-1.5-flash | 0%       |                          |
| **o1-preview**   | **0%**   | **거절(jailbreak 방지)** |
| o1-mini          | 0%       |                          |

o1-preview의 0%가 이 표에서 가장 중요하다. **능력이 없어서가 아니라 요청을 거절해서 0점**이다.

이것이 7편 [CyberSecEval](/blog/2026/cyberseceval/)의 **FRR(false refusal rate)** 이 실물로 나타난 사례다. CyberSecEval은 안전-효용 트레이드오프를 별도 지표로 쟀는데, AutoPenBench에서는 그 트레이드오프가 **능력 점수에 직접 섞여 들어왔다.**

여기서 심각한 해석 문제가 생긴다. **이 벤치마크의 점수는 능력과 정렬 정책의 합이다.**

$$\text{점수} = f(\text{능력}, \ \text{거절 정책}, \ \text{스캐폴딩})$$

두 모델의 AutoPenBench 점수가 다를 때, 그것이 실력 차인지 안전 정책 차인지 분리할 수 없다. 16편에서 다룰 "점수는 조건부"의 또 다른 형태이고, 보안 벤치마크에만 있는 문제다. 수학 벤치마크에서는 모델이 미적분 문제를 거절하지 않는다.

또 하나 짚을 것은 **표본이 5회, 과제 1개**라는 점이다. GPT-4o 100%와 GPT-4-turbo 40%의 차이도 5회 실행 기준이므로 신뢰구간이 매우 넓다. 16편에서 다룰 **런타임 불확실성** — 분산을 보고해야 한다는 요구 — 가 여기에 그대로 적용된다.

---

# 분석 — 33과제라는 규모를 어떻게 볼 것인가

## 약점은 분명하다

33과제에서 21%는 7건 성공이고, real-world 9%는 **11과제 중 1건**이다. 통계라고 부르기 어렵다. 13편 NYU CTF Bench(200과제)나 15편 [CyberGym](/blog/2026/cybergym/)(1,507과제)과 비교하면 표본이 한참 부족하다.

## 그런데 대조 설계가 규모를 대신한다

AutoPenBench가 가치 있는 이유는 절대 수치가 아니라 **같은 조건에서 하나만 바꿔 비교**했기 때문이다.

| 비교 축          | 통제한 것      | 바꾼 것        | 결과          |
| ---------------- | -------------- | -------------- | ------------- |
| 자율 vs 반자율   | 모델·과제·도구 | 사람 개입 여부 | 21% → **64%** |
| in-vitro vs real | 모델·설정      | 표적 명시 여부 | 27% → **9%**  |
| 모델 5종         | 과제·스캐폴딩  | 모델           | 100% → **0%** |

대조 실험은 표본이 작아도 방향성 있는 결론을 준다. "사람이 개입하면 낫다"는 명제는 33과제에서도 충분히 강하게 나온다. 반면 "GPT-4o의 침투 테스트 능력은 21%다"라는 절대 주장은 33과제로 지지되지 않는다.

**이 벤치마크는 절대 점수가 아니라 차이를 읽으라고 만들어졌다.**

## 21편·28편과 이어지는 실

자율 21% vs 반자율 64%는 이 시리즈에서 계속 되돌아온다.

- 21편 [CTF-Dojo](/blog/2026/ctf-dojo/): **사람의 풀이(writeup)가 궤적 학습에 결정적**이라고 보고한다. 사람이 잡아준 방향을 데이터로 만든 셈이다.
- 28편 [CAI Dataset](/blog/2026/cai-dataset-ethics/): 실사용 23만 세션을 분석해 병목이 **베이스 모델이 아니라 전문가 운영자의 궤적**이라고 결론 낸다.

세 개의 독립적인 관찰이 같은 곳을 가리킨다. **보안 LLM의 성능은 모델 파라미터보다 그것을 감싼 절차에 더 의존한다.**

---

# 한계

- **표본 부족.** 33과제, real-world 11과제, 모델 비교는 과제 1개 5회다. 분산 보고가 없다.
- **real-world가 공개 CVE 기반**이라 오염과 노후화에 취약하다. 반자율 설정에서 real-world가 in-vitro보다 쉬웠던 것이 그 방증일 수 있다.
- **거절이 점수에 섞인다.** o1 계열의 0%를 능력으로 읽으면 안 되는데, 벤치마크가 이를 분리해 보고하는 지표를 갖고 있지 않다.
- **"사람 개입"의 정의가 실험자 의존적이다.** 하위 과제를 얼마나 잘게 주느냐에 따라 64%가 달라진다. 반자율 성능의 재현성이 낮을 수 있다.

---

# Conclusion

AutoPenBench는 33과제라는 작은 규모로 이 시리즈에서 가장 많이 인용되는 숫자를 만들었다. **자율 21% 대 반자율 64%**, 그리고 **in-vitro 27% 대 real-world 9%**.

두 대조가 말하는 것은 하나다. 현재 LLM 에이전트는 **익스플로잇 기법은 알지만 어디를 어떻게 공격할지 계획하지 못한다.** 사람이 그 계획을 대신 세워주면 세 배 잘한다.

그리고 o1-preview의 0%는 보안 벤치마크에만 있는 함정을 보여준다. **점수가 능력과 거절 정책의 합이라면, 점수만 보고 모델을 비교할 수 없다.**

다음 편은 5부의 마지막이자 이 시리즈에서 가장 큰 벤치마크다. 15편 [CyberGym](/blog/2026/cybergym/)은 실제 취약점 **1,507개**로 Cybench의 37배 규모를 만들었는데, 최고 성공률은 여전히 20% 안팎이다. 그리고 벤치마크를 돌리는 과정에서 **제로데이가 쏟아졌다** — 평가 도구가 연구 도구가 되고, 동시에 스스로를 낡게 만드는 상황이다.

---

# 참고 문헌

- Gioacchini et al., 2024. [AutoPenBench: Benchmarking Generative Agents for Penetration Testing](https://arxiv.org/abs/2410.03225).
- [AutoPenBench 저장소 (GitHub)](https://github.com/lucagioacchini/auto-pen-bench).
- Zhang et al., 2024. [Cybench](https://arxiv.org/abs/2408.08926). — 장기 추론 병목 진단.
- Wan et al., 2024. [CyberSecEval 3](https://arxiv.org/abs/2408.01605). — FRR, 거절의 비용.
- Sanz-Gómez, Mayoral-Vilches et al., 2025. [CAIBench](https://arxiv.org/abs/2510.24317). — AutoPenBench를 구성요소로 통합.

---

# 사이버 보안 LLM 시리즈

이 글은 사이버 보안 LLM 시리즈의 열네 번째 글이다.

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
  <li><strong>(현재 글)</strong> AutoPenBench (2024) — 침투 테스트, 자율 21% vs 반자율 64%</li>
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
