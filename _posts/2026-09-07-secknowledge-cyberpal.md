---
layout: post
title: "SecKnowledge / CyberPal.AI: 지식베이스를 인스트럭션으로 번역하다"
date: 2026-09-07 10:00:00 +0900
description: "사이버 보안 LLM 시리즈 #20 — MITRE ATT&CK·CWE·CAPEC는 이미 스키마다. 그 구조를 40만 건의 지시로 옮긴 방법과, 24% 대 10%가 말해주는 것"
categories: [paper]
tags: [llm, cybersecurity, security, dataset, instruction-tuning, mitre, paper]
giscus_comments: true
related_posts: true
featured: false
---

> [CyberPal.AI: Empowering LLMs with Expert-Driven Cybersecurity Instructions](https://arxiv.org/abs/2408.09304) (Levi et al., IBM Research, arXiv 2024)

# Introduction

18편 [Primus](/blog/2026/primus/)의 인스트럭션 데이터는 835건이었고, 19편 [RedSage](/blog/2026/redsage/)는 LLM으로 266K 멀티턴을 합성했다. 두 접근 모두 인스트럭션을 **만들어내야 하는 것**으로 취급한다.

SecKnowledge는 다른 전제에서 출발한다.

> **사이버 보안에는 이미 사람이 수십 년 동안 구조화해둔 지식베이스가 있다.**

MITRE ATT&CK은 공격 기법을 전술·기법·절차로 계층화해놨다. CWE는 약점 유형을 분류해놨다. CAPEC은 공격 패턴을, CVE는 개별 취약점을, Sigma는 탐지 규칙을 정리해놨다. 전부 **스키마가 정의된 공개 데이터**다.

이런 자산은 다른 도메인에 흔치 않다. 의료의 UMLS나 법률의 판례 DB 정도가 비교 대상일 텐데, 보안 쪽은 그것들이 전부 무료 공개이고 기계가 읽을 수 있는 형태다.

SecKnowledge는 이 구조를 인스트럭션으로 번역해 **약 40만 건**을 만들었다. 그리고 그것으로 세 모델을 튜닝해 CyberPal.AI를 만들었다.

결과에서 눈여겨볼 것은 두 숫자의 격차다.

| 평가 대상                                 | 개선 폭           |
| ----------------------------------------- | ----------------- |
| 학습 과제와 정렬된(training-aligned) 과제 | 평균 최대 **24%** |
| 공개 벤치마크                             | 평균 최대 **10%** |

24%와 10%. 이 격차가 무엇을 뜻하는지가 이 편에서 가장 중요한 논점이다.

---

# Background — 왜 구조화된 지식베이스인가

## 네 가지 표준과 그 관계

8편 [CTIBench](/blog/2026/ctibench/)에서 CVE·CWE·CVSS·ATT&CK을 다뤘다. 여기서는 그 관계에 주목한다.

| 표준   | 무엇인가           | 예                                       |
| ------ | ------------------ | ---------------------------------------- |
| CVE    | 개별 취약점 식별자 | CVE-2021-44228 (Log4Shell)               |
| CWE    | 약점 **유형**      | CWE-502 (신뢰할 수 없는 데이터 역직렬화) |
| CAPEC  | 공격 **패턴**      | CAPEC-586 (객체 주입)                    |
| ATT&CK | 실제 공격 **기법** | T1059 (명령·스크립트 인터프리터)         |
| Sigma  | 탐지 **규칙**      | 로그에서 해당 행위를 찾는 쿼리           |

이 다섯이 서로 연결된다. 하나의 CVE는 어떤 CWE에 속하고, 그 CWE는 어떤 CAPEC 패턴으로 악용되고, 그 패턴은 어떤 ATT&CK 기법으로 실행되고, 그 기법은 어떤 Sigma 규칙으로 탐지된다.

**이 연결 자체가 학습시킬 가치가 있는 지식**이다. 그리고 이미 그래프로 정리되어 있다 — 그 그래프가 **BRON**이다.

## 스키마가 있으면 인스트럭션을 찍어낼 수 있다

구조화 데이터의 장점은 **템플릿화**가 가능하다는 것이다. ATT&CK 기법 하나에 대해 다음이 자동으로 만들어진다.

- "T1059.001은 무엇인가?" → 설명 필드
- "T1059.001을 탐지하려면?" → 탐지 필드
- "T1059.001을 완화하려면?" → 완화 필드
- "이 절차 설명은 어떤 기법인가?" → 절차 필드 역방향

사람이 쓸 필요가 없고, **환각이 원천적으로 없다.** 출처가 권위 있는 구조화 데이터이기 때문이다. 10편에서 지적한 "LLM이 만든 문항을 LLM이 푼다"는 순환성 문제에서도 자유롭다.

---

# 데이터셋 구성 — 두 단계

## 1단계: 스키마 기반 생성 — 152,874건

도메인 전문성으로 미리 정의한 스키마에 따라, 전용 파서로 구조화 데이터를 읽어 인스트럭션을 만든다.

| 소스             | 인스트럭션 수 | 성격                             |
| ---------------- | ------------- | -------------------------------- |
| **BRON**         | **62,227**    | CVE↔CWE↔CAPEC↔ATT&CK 연결 그래프 |
| **MITRE ATT&CK** | **45,901**    | 전술·기법·절차                   |
| Sigma 규칙       | 9,329         | 탐지 규칙                        |
| CVE              | 8,447         | 개별 취약점                      |
| 위협 보고서      | 4,500         | 서술형 인텔리전스                |
| CWE              | 4,080         | 약점 유형                        |
| CAPEC            | 3,917         | 공격 패턴                        |
| 보안 위키·포럼   | (나머지)      | 비정형 지식                      |
| **합계**         | **152,874**   | —                                |

BRON이 가장 많다는 점이 이 데이터셋의 성격을 말해준다. 개별 항목의 지식보다 **항목들 사이의 관계**를 더 많이 학습시킨다. 18편 Primus에서 계속사전학습이 CTI-RCM(CVE→CWE 매핑)을 +14.7% 올린 것과 같은 능력을 겨냥한 셈인데, 여기서는 그것을 사전학습이 아니라 인스트럭션으로 직접 가르친다.

## 2단계: 콘텐츠 기반 합성 확장 — 약 250,000건

152,874건은 스키마가 허용하는 만큼만 나온다. 형태가 반복적이고 다양성이 부족하다. 그래서 확장한다.

방법은 **Evol-Instruct와 Self-Instruct의 융합**이다.

- **Self-Instruct**: 기존 인스트럭션을 시드로 새 인스트럭션을 생성한다.
- **Evol-Instruct**: 기존 인스트럭션을 더 복잡하게 진화시킨다 (제약 추가, 추론 단계 심화 등).

문제는 이 과정이 **환각을 만든다**는 것이다. LLM에게 보안 인스트럭션을 새로 지어내라고 하면 존재하지 않는 CVE 번호나 틀린 기법 설명이 섞인다. 1단계의 강점(환각 없음)이 2단계에서 무너질 위험이 있다.

논문의 대응이 **인스트럭션 라우팅(instruction routing)**이다. 생성된 인스트럭션을 그 근거가 되는 콘텐츠에 묶어(content-grounded) 검증 경로를 태운다. 근거 문서 없이 떠도는 인스트럭션을 걸러내는 장치다.

$$\mathcal{D}_{\text{SecKnowledge}} = \underbrace{\mathcal{D}_{\text{스키마}}}_{152{,}874} \cup \underbrace{\mathcal{D}_{\text{합성}}}_{\approx 250{,}000} \approx 400{,}000$$

---

# 모델 — CyberPal.AI

세 개의 서로 다른 베이스 모델에 같은 데이터를 적용했다.

| 베이스 모델              | 크기  |
| ------------------------ | ----- |
| Llama-3-instruct         | 8B    |
| Mistral-instruct v0.3    | 7B    |
| Phi-3-medium-4k-instruct | 14B급 |

세 모델을 쓴 것은 좋은 설계다. **데이터의 효과가 특정 모델의 특성이 아님**을 보이기 때문이다. 18편 Primus와 19편 RedSage가 각각 단일 모델(Llama-3.1-8B)에서만 검증한 것과 대비된다.

---

# Experiments — 24%와 10%

| 평가 대상      | 평균 개선    | 의미                                 |
| -------------- | ------------ | ------------------------------------ |
| 학습 정렬 과제 | 최대 **24%** | 학습 데이터와 같은 형태의 과제       |
| 공개 벤치마크  | 최대 **10%** | 학습 중 직접 노출되지 않은 과제 유형 |

논문은 공개 벤치마크 개선을 두고 "해당 과제 유형에 직접 학습된 적이 없음에도" 개선됐다고 강조한다. 즉 일반화가 일어났다는 주장이다.

이 주장은 타당하지만, **격차 자체도 함께 읽어야 한다.**

## 격차를 어떻게 읽을 것인가

24% → 10%는 **일반화 손실이 절반 이상**이라는 뜻이다. 이것은 실패가 아니라 정상이다. 학습 분포와 평가 분포가 다르면 개선 폭이 줄어드는 것이 당연하다.

문제는 이 격차가 **이 분야에서 거의 보고되지 않는다**는 점이다. 대부분의 도메인 LLM 논문은 유리한 쪽 숫자만 제목에 쓴다. SecKnowledge가 두 숫자를 모두 보고한 것은 오히려 정직한 편이다.

16편 [벤치마크를 어떻게 속이는가](/blog/2026/security-benchmark-pitfalls/)에서 다룬 **benchmaxxing** 위험이 여기서 구체적으로 보인다. 만약 학습 데이터를 평가 벤치마크의 형식에 더 맞췄다면 10%는 더 올라갔을 것이고, 그 상승분은 능력이 아니라 형식 적응이었을 것이다. 두 숫자를 나란히 보고하는 관행이 이 분야에 필요하다.

## 24%가 무의미한 것은 아니다

반대로, 학습 정렬 과제의 24%를 "당연하니 무시"해서도 안 된다. 실무에서 모델을 배포할 때 마주하는 과제는 대체로 **알려진 형태**다. SOC 분석가가 던지는 질문은 공개 벤치마크 문항보다 SecKnowledge의 스키마 기반 인스트럭션에 가깝다.

즉 두 숫자는 다른 질문에 답한다.

- **24%**: "우리가 예상한 과제에서 얼마나 나아지나" → 배포 성능
- **10%**: "예상 못 한 과제에서 얼마나 나아지나" → 일반화 능력

---

# 후속 — CyberPal 2.0 / SecKnowledge 2.0

이 계열은 이후 확장됐다. 후속 작업은 **추론 사슬(chain-of-thought)을 강화한** SecKnowledge 2.0으로 4B~20B 규모의 보안 특화 소형 모델군을 만든다.

핵심 변화는 두 가지다.

- **전문가가 추론 형식을 조종한다(expert-in-the-loop steering).** 어떤 형태의 추론 단계를 밟을지를 사람이 설계한다.
- **LLM 기반 다단계 그라운딩**으로 각 추론 단계를 근거에 묶는다.

18편 Primus가 강한 모델(o1-preview, DeepSeek-R1)에서 추론을 **증류**했다면, 여기서는 추론 형식을 **설계**한다. [Let's Verify Step by Step](/blog/2026/lets-verify-step-by-step/)의 과정 감독과 발상이 통한다 — 결과만이 아니라 과정의 형태를 다룬다.

---

# 분석 — 이 접근의 조건

SecKnowledge가 성립하는 조건이 있다. **그 도메인에 잘 정리된 공개 지식베이스가 있어야 한다.**

| 조건                   | 사이버 보안             | 대부분의 도메인 |
| ---------------------- | ----------------------- | --------------- |
| 공개 구조화 지식베이스 | ATT&CK, CWE, CAPEC, CVE | 드묾            |
| 항목 간 관계 그래프    | BRON                    | 드묾            |
| 기계 판독 가능 형식    | JSON/STIX               | 드묾            |
| 무료 라이선스          | 대체로 예               | 드묾            |

이 조건이 갖춰진 덕분에 **환각 없는 15만 건**을 사람 손 없이 만들 수 있었다. 다른 도메인에서 같은 방법을 쓰려면 지식베이스부터 만들어야 하고, 그것이 더 비싸다.

역으로 이 접근의 한계도 조건에서 나온다.

- **지식베이스에 없는 것은 못 가르친다.** ATT&CK은 알려진 기법의 목록이다. 새로운 공격, 제로데이, 창의적 조합은 여기 없다.
- **지식베이스의 편향을 물려받는다.** ATT&CK은 엔터프라이즈 환경 중심이고, ICS·모바일 커버리지는 상대적으로 얇다. 12편 [SECURE](/blog/2026/secure-benchmark/)가 ICS를 따로 겨냥한 이유이기도 하다.
- **선언적 지식에 치우친다.** "T1059가 무엇인지"는 가르치지만 "실제로 이 시스템을 어떻게 뚫는지"는 가르치지 않는다.

마지막 항목이 14·19편과 이어지는 공통 공백이다. **7부에서 다룬 세 데이터셋 모두 선언적 지식과 자문 능력을 다루고, 실행 능력은 다루지 않는다.**

---

# 한계

- **합성 확장분 25만 건의 품질 검증이 얇다.** 인스트럭션 라우팅이 환각을 얼마나 줄였는지 정량 지표가 부족하다.
- **"최대 24%"의 최대**가 어떤 과제에서 나온 값인지에 따라 평균적 기대치가 달라진다.
- 데이터셋 공개 범위가 18편 Primus만큼 명확하지 않다. 재현성 측면에서 Primus 쪽이 앞선다.

---

# Conclusion

SecKnowledge는 사이버 보안이 가진 특수한 자산 — **수십 년치 구조화된 공개 지식베이스** — 을 인스트럭션 데이터로 바꾸는 방법을 보여줬다. 환각 없이 15만 건을 만들고, 합성으로 40만 건까지 늘렸다.

그리고 이 분야에 필요한 보고 관행 하나를 보여줬다. **학습 정렬 과제(24%)와 공개 벤치마크(10%)를 함께 보고하는 것.** 두 숫자의 격차가 곧 일반화의 크기이고, 하나만 보고하면 어느 쪽이든 오해를 만든다.

7부를 여기서 마친다. 네 편(지형도, Primus, RedSage, SecKnowledge)이 각각 사전학습·멀티턴·구조화 지식이라는 다른 길을 갔지만, 도달한 곳은 같다. **모델이 보안을 더 잘 안다.** 그런데 아는 것과 하는 것은 다르다. 6편 [CAIBench](/blog/2026/caibench/)가 정량화한 지식-실전 간극이 학습 데이터 층위에서도 그대로 남아 있는 것이다.

8부는 그 간극을 겨냥한다. 21편 [CTF-Dojo](/blog/2026/ctf-dojo/)는 **실행 가능한 환경에서 검증된 궤적**으로 에이전트를 학습시킨다. 텍스트를 읽히는 것이 아니라 도구를 쓰게 만드는 데이터가 어떻게 생겼는지, 그리고 그것이 왜 486건만으로 충분했는지를 본다.

---

# 참고 문헌

- Levi, Alluouche, Ohayon, Puzanov, 2024. [CyberPal.AI: Empowering LLMs with Expert-Driven Cybersecurity Instructions](https://arxiv.org/abs/2408.09304). IBM Research.
- [Toward Cybersecurity-Expert Small Language Models](https://arxiv.org/abs/2510.14113) — CyberPal 2.0 / SecKnowledge 2.0 후속 작업.
- [MITRE ATT&CK](https://attack.mitre.org/) · [CWE](https://cwe.mitre.org/) · [CAPEC](https://capec.mitre.org/) — 1단계 생성의 소스.
- [BRON](https://github.com/ALFA-group/BRON) — CVE·CWE·CAPEC·ATT&CK 연결 그래프.
- Wang et al., 2023. [WizardLM: Empowering Large Language Models to Follow Complex Instructions](https://arxiv.org/abs/2304.12244). — Evol-Instruct.
- Wang et al., 2023. [Self-Instruct: Aligning Language Models with Self-Generated Instructions](https://arxiv.org/abs/2212.10560). ACL 2023.

---

# 사이버 보안 LLM 시리즈

이 글은 사이버 보안 LLM 시리즈의 스무 번째 글이다.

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
  <li><strong>(현재 글)</strong> SecKnowledge / CyberPal.AI (2024) — 지식베이스를 40만 건의 인스트럭션으로</li>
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
