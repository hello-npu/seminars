# NPU 메모리 계층과 데이터 재사용 — 학습 가이드

> NPU의 메모리 구조와 데이터 재사용(reuse)으로 얻는 효율. 온칩 메모리(SRAM)와 오프칩 메모리(DRAM) 간의 대역폭 한계를 극복하기 위한 NPU의 메모리 관리 전략을 다룬다.

## 학습 계약

**대상 독자·범위**: 컴퓨터 구조와 딥러닝의 기초를 아는 학부 고학년/초급 엔지니어를 대상으로 한다. 1~4장은 원리와 정량 모델, 5~8장은 CNN 가속기의 확장 기법, 뒤의 장은 Transformer/LLM과 자기 점검을 다룬다. 특정 제품의 구현 지침이 아니라, 서로 다른 NPU를 비교할 때 쓸 수 있는 사고 도구를 만드는 것이 목표다.

### 이 문서를 마치면 할 수 있어야 하는 것

1. 저장 위치(RF·SRAM·DRAM/HBM)와 이동 경로(NoC(Network-on-Chip)·메모리 인터페이스)를 구분해 NPU 메모리 시스템을 그린다.
2. CONV/GEMM 루프에서 weight·activation·partial sum(psum)의 재사용 기회를 찾고, 재사용 인수와 계층별 트래픽을 산정한다.
3. WS·OS·RS·NLR dataflow(데이터플로우)를 고정된 제품 분류가 아니라 특정 메모리 계층에 대한 시공간 매핑으로 설명한다.
4. 연산강도와 ridge point를 같은 단위로 계산해 memory-bound와 compute-bound를 판별한다.
5. tiling·fusion·sparsity·PIM·attention I/O·KV cache가 각각 어떤 이동을 줄이고 어떤 비용을 새로 만드는지 비교한다.

### 선수 지식과 표기 규칙

- **선수 지식**: 행렬 곱, CNN의 filter/activation/feature map, byte와 bit, SRAM과 DRAM의 차이. 읽다가 질문했거나 이해하기 어려웠던 용어와 약어는 [학습 용어 사전](GLOSSARY.md)에 누적하며, 표준 정의는 문서 끝 [용어집](#용어집)에서도 확인할 수 있다.

#### 선수 지식 용어 요약

| 구분 | 용어와 정식 명칭 | 간단한 정의 | 관련 본문 |
|---|---|---|---|
| 저장 계층 | **RF** (Register File) | PE(Processing Element, 연산 유닛)가 곧 사용할 weight·activation과 계산 중인 값을 두는 가장 작고 가까운 저장소 | [저장 위치와 이동 경로 분리](#저장-위치와-이동-경로-분리) |
| 저장 계층 | **SRAM** (Static Random-Access Memory) | 전원이 공급되는 동안 주기적인 새로 고침 없이 값을 유지하는 빠른 메모리. NPU에서는 여러 PE가 공유하는 온칩 global buffer나 scratchpad로 흔히 사용한다 | [저장 위치와 이동 경로 분리](#저장-위치와-이동-경로-분리) |
| 저장 계층 | **DRAM** (Dynamic Random-Access Memory) | 값을 유지하려면 주기적인 새로 고침이 필요한 고밀도 메모리. 보통 칩 밖에서 모델과 activation을 저장하며, 온칩 메모리보다 크지만 접근 비용이 높다 | [계층별 접근 에너지 모델](#계층별-접근-에너지-모델) |
| 저장 계층 | **HBM** (High Bandwidth Memory) | 여러 DRAM 칩을 적층하고 넓은 인터페이스로 연결해 높은 대역폭을 제공하는 메모리. 여전히 RF·온칩 SRAM보다 먼 저장 계층이다 | [저장 위치와 이동 경로 분리](#저장-위치와-이동-경로-분리) |
| dataflow | **WS** (Weight-Stationary) | 선택한 weight tile을 RF나 PE 가까이에 머물게 하여 weight 재로드를 줄이는 실행 매핑 | [WS OS RS NLR 매핑 표](#ws-os-rs-nlr-매핑-표) |
| dataflow | **OS** (Output-Stationary) | 하나의 output을 만드는 partial sum(psum)을 reduction이 끝날 때까지 PE 가까이에 유지하여 중간 누적값 이동을 줄이는 실행 매핑 | [WS OS RS NLR 매핑 표](#ws-os-rs-nlr-매핑-표) |
| dataflow | **RS** (Row-Stationary) | convolution의 filter row·sliding input row·psum 재사용을 함께 높이도록 1차원 convolution 작업을 PE에 배치하는 실행 매핑 | [RS를 사이클 그림보다 안전하게 이해하기](#rs를-사이클-그림보다-안전하게-이해하기) |
| dataflow | **NLR** (No-Local-Reuse) | PE의 작은 RF에서는 재사용하지 않는 실행 매핑. global buffer나 PE 사이의 재사용까지 없다는 뜻은 아니다 | [WS OS RS NLR 매핑 표](#ws-os-rs-nlr-매핑-표) |
| 연산 | **CONV** (Convolution, 합성곱) | 작은 filter를 입력 위에서 이동시키며 대응 원소의 곱을 더해 output feature map을 만드는 연산 | [공통 CONV 트래픽 예제](#공통-conv-트래픽-예제) |
| 연산 | **GEMM** (General Matrix-Matrix Multiplication) | 두 행렬을 곱해 새 행렬을 만드는 일반 행렬 곱 `C=A×B`. CONV와 신경망의 여러 연산을 이 형태로 바꾸어 실행할 수 있다 | [Systolic Array — 이웃 전달로 shared read 줄이기](#32-systolic-array--이웃-전달로-shared-read-줄이기) |
| CNN 데이터 | **feature map** | CNN layer의 입력이나 출력 activation을 channel·높이·너비의 공간 구조로 모아 놓은 데이터. 입력과 출력 모두를 가리킬 수 있는 일반 용어다 | [공통 CONV 트래픽 예제](#공통-conv-트래픽-예제) |
| CNN 데이터 | **ifmap** (Input Feature Map) | 현재 CNN layer로 들어오는 input feature map. 첫 layer에서는 입력 이미지에 가깝고, 이후 layer에서는 보통 앞 layer가 만든 feature map이다 | [공통 CONV 트래픽 예제](#공통-conv-트래픽-예제) |
| 중간값 | **partial sum(psum)** | 여러 곱셈 결과를 모두 더하기 전에 accumulator에 저장된 중간 누적값. 필요한 reduction이 끝나야 최종 output이 된다 | [reuse 인수 정의](#reuse-인수-정의) |
| 최적화 | **tiling** | 큰 tensor와 연산 범위를 작은 tile로 나누어 RF나 SRAM에 맞추고, tile 안에서 데이터를 재사용하는 기법 | [Tiling이란? — 큰 연산을 온칩에 맞게 나누기](#tiling이란--큰-연산을-온칩에-맞게-나누기) |
| 최적화 | **fusion** | 연속된 layer나 연산을 함께 실행해 중간 activation을 DRAM에 썼다가 다시 읽는 일을 줄이는 기법 | [producer intermediate 원리](#producer-intermediate-원리) |
| 최적화 | **sparsity** | weight나 activation에서 0 또는 생략 가능한 값이 많은 성질. 0의 연산과 전송을 건너뛸 수 있지만 위치 metadata와 불규칙 처리 비용이 생긴다 | [재사용과 희소성 구분](#재사용과-희소성-구분) |
| 구조 | **PIM** (Processing-in-Memory) | 연산을 메모리 내부나 가까이에 배치해 선택한 경계의 장거리 데이터 이동을 줄이는 구조. 모든 데이터 이동을 없애는 것은 아니다 | [PIM 경계 회계](#pim-경계-회계) |

RF→SRAM→DRAM/HBM은 일반적으로 용량이 커지는 대신 연산기에서 멀어지는 저장 계층이다. WS·OS·RS·NLR은 전체 하드웨어를 고정적으로 분류하는 이름이 아니라, **어떤 데이터를 어느 계층에 얼마나 오래 두어 이동을 줄이는가**를 요약한 dataflow 이름이다.

#### 실제 NPU 구조 사례 — Eyeriss v1에서 DRAM·SRAM·PE 찾기

아래 그림은 개념만 나열한 가상 NPU가 아니라, **실제로 65 nm 공정으로 제작된 CNN 가속기 Eyeriss v1**의 공개 구조와 칩 사양을 학습용으로 다시 그린 것이다. 모든 NPU가 Eyeriss와 같지는 않지만, `오프칩 DRAM → 온칩 SRAM → NoC → PE 로컬 저장소 → MAC`이라는 위치 관계를 처음 익히기에 좋은 실제 사례다.

![실제 제작된 Eyeriss v1에서 오프칩 DRAM, 108 KB 온칩 SRAM global buffer, NoC, 12×14 PE 배열과 PE 내부 SRAM·register·MAC의 위치를 나타낸 구조도](assets/eyeriss-v1-memory-hierarchy.png)

그림은 왼쪽에서 오른쪽으로 다음 순서로 읽는다.

1. **오프칩 DRAM**에는 전체 모델의 weight와 activation처럼 큰 데이터를 둔다. Eyeriss 연산 다이 바깥에 있으므로 데이터를 가져오거나 돌려보낼 때 칩 경계를 넘는 `DRAM traffic`이 발생한다.
2. 칩 안으로 들어온 데이터는 우선 **108 KB global buffer**에 tile 단위로 머문다. 이것이 여러 PE가 공유하는 **온칩 SRAM**이다.
3. **NoC(Network-on-Chip)**는 SRAM에 저장된 tile을 필요한 PE들에 전달하거나 공유한다. NoC는 메모리가 아니라 칩 내부의 **이동 경로**다.
4. Eyeriss v1에는 `12×14=168`개의 **PE(Processing Element)**가 있다. PE 하나는 weight용 `448 B SRAM`, activation용 `24 B register`, psum용 `48 B register`, `16-bit MAC`을 갖는다. 같은 값을 이 작은 로컬 저장소에서 재사용하면 DRAM과 global buffer를 다시 읽는 횟수를 줄일 수 있다.
5. 계산된 output은 반대 방향으로 global buffer를 거쳐 DRAM에 기록될 수 있다. 따라서 화살표는 단방향 파이프가 아니라 read와 write가 모두 가능한 데이터 이동 경계를 뜻한다.

> **그림의 한계:** 이것은 Eyeriss v1의 메모리 계층을 이해하기 쉽게 단순화한 교육용 재구성이다. 현대 NPU는 HBM, cache, 여러 단계의 SRAM, DMA(Direct Memory Access, 직접 메모리 접근) 엔진 등을 더 가질 수 있으므로, 용량과 연결 방식은 제품마다 다르다. 그래도 **저장 위치(DRAM·SRAM·register)와 이동 경로(memory interface·NoC)를 분리해서 읽는 방법**은 그대로 적용할 수 있다.

**구조와 수치 출처:** [MIT 박사학위논문 Chapter 4, Figure 4-1·Table 4.3](https://dspace.mit.edu/server/api/core/bitstreams/d040b949-ea2d-4541-b207-ac26ee270132/content)과 [Eyeriss JSSC 2017](https://doi.org/10.1109/JSSC.2016.2616357)을 바탕으로 외부 도판을 복사하지 않고 다시 그렸다. 편집 가능한 원본은 [`assets/eyeriss-v1-memory-hierarchy.mmd`](assets/eyeriss-v1-memory-hierarchy.mmd)다.

#### 선수 지식 개념 관계도

![CONV와 GEMM을 tile과 dataflow로 PE에 배치하고, DRAM/HBM에서 SRAM·NoC·RF·MAC·accumulator로 이어지는 저장 계층 및 fusion·sparsity·PIM의 관계](assets/npu-prerequisite-concept-map.png)

**그림 출처와 재구성 기준:** 위 PNG는 외부 도판을 그대로 복사한 것이 아니라 다음 1차 자료의 구조와 정의를 바탕으로 이 가이드의 선수 지식 범위에 맞게 새로 그렸다.

- [Eyeriss: A Spatial Architecture for Energy-Efficient Dataflow](https://eems.mit.edu/wp-content/uploads/2016/04/eyeriss_isca_2016.pdf) — Figure 1의 `DRAM → global buffer → PE array → RF` 구조와 WS·OS·RS·NLR dataflow taxonomy
- [Efficient Processing of Deep Neural Networks: A Tutorial and Survey](https://arxiv.org/abs/1703.09039) — Figures 25~30의 dataflow 설명과 sparsity·near/in-memory processing 개요
- [Timeloop/Accelergy Mapping 문서](https://timeloop.csail.mit.edu/v4/output-formats/mapping) — loop tiling·permutation·spatial execution을 mapping의 주요 결정으로 구분하는 기준
- [Fused-Layer CNN Accelerators](https://compas.cs.stonybrook.edu/~mferdman/downloads.php/MICRO16_Fused_Layer_CNN_Accelerators.pdf) — 연속 layer의 중간 feature map을 온칩에 유지해 off-chip 이동을 줄이는 fusion 개념

- **연산 수**: 별도 표시가 없으면 `1 MAC = 곱셈 1회 + 덧셈 1회 = 2 ops`로 계산한다. 논문이 MAC/byte를 쓰면 그 논문의 정의를 그대로 표시한다.
- **트래픽 경계**: `DRAM traffic`·`global-buffer traffic`·`RF access`처럼 트래픽을 산정할 때 기준으로 삼은 경계를 반드시 명시하고, 서로 다른 경계의 byte를 섞지 않는다.
- **에너지 수치**: `1×·2×·6×·200×`는 Eyeriss 논문이 사용한 상용 65nm 공정 기반의 **접근당 예시값**이지 모든 NPU에 적용되는 상수가 아니다.
- **단위**: `GB/s`는 논문 표기(십진)를 따르고, 저장 용량은 가능하면 이진 단위 `KiB·MiB`를 쓴다.
- **출처**: 정량 주장에는 원 논문이나 저자/기관의 공식 페이지를 우선한다. 링크가 열린다는 사실과 그 링크가 주장을 입증한다는 사실은 별개다.

### 용어 표기 규약

표기·형식의 권위는 이 규약이, 용어의 의미 정의는 [용어집](#용어집)이 가진다. 아래 표기를 문서 전체에서 강제한다.

| 개념 | 통일 표기 | 피할 표기 |
|---|---|---|
| partial sum | 처음에는 `partial sum(psum)`으로 함께 표기하고, 이후에는 `psum` 사용 | 한글 `부분합` 단독 반복 |
| dataflow | 최초 `dataflow(데이터플로우)` 후 `dataflow` | `데이터플로우` 단독 반복 |
| reuse | 최초 `재사용(reuse)` 후 문맥에 맞춰 | 무원칙 혼용 |
| traffic | `traffic`, 경계 결합 시 `DRAM traffic`·`global-buffer traffic` | `트래픽` 반복 |
| NoC | 최초 `NoC(Network-on-Chip)` 후 `NoC` | `Network-on-Chip` 반복 |
| activation / feature map | 저장·전송 대상은 `activation`, CNN 공간맵은 `feature map` | 한글 `특징맵` 본문 반복 |
| global buffer | 일반 명사는 소문자 `global buffer`, 경계어는 `global-buffer traffic` | 산문에서 대문자 `Global Buffer`(Eyeriss 고유 라벨·용어집 표제어만 대문자) |

- **예방 표기**: 한글은 `온칩`(붙여쓰기, `온-칩` 금지), 모델명은 대문자 `Roofline`, 능선점은 `ridge point`(한글 `능선점` 금지).
- **경계 결합어**: 경계명으로 쓸 때는 `global-buffer traffic`·`DRAM traffic`·`RF access`처럼 하이픈으로 결합하고, 일반 명사일 때만 `global buffer`로 쓴다.
- **원문 인용 예외**: 원문 표·도면의 라벨을 그대로 인용할 때는 위 통일 표기를 강제하지 않는다(예: Eyeriss 에너지 표의 `Global Buffer`, `0.5 kB`).
- **단위 세부**: 저장 용량은 이진 `KiB·MiB`를 기본으로 하되, 원문이 다르게 쓴 값(Eyeriss `0.5 kB`/`>100 kB`, Fused-Layer `362 KB`)은 **원문 표기를 보존**한다. 대역폭은 `GB/s`(십진). 약어(NPU·DNN·PE·OI 등)는 최초 등장 시 한 번 풀어 쓴다.

## 목차

- [Part I. 메모리 계층과 데이터 이동의 기본 원리](#part-i-메모리-계층과-데이터-이동의-기본-원리)
  - [0. 개요 — 왜 NPU 메모리 계층과 데이터 재사용을 알아야 하는가](#0-개요--왜-npu-메모리-계층과-데이터-재사용을-알아야-하는가)
  - [1. 메모리 계층 구조와 설계 원리 (RF·SRAM·DRAM/HBM + NoC)](#1-메모리-계층-구조와-설계-원리-rfsramdramhbm--noc)
  - [2. 데이터 재사용과 데이터플로우 Taxonomy (WS·OS·RS·NLR)](#2-데이터-재사용과-데이터플로우-taxonomy-wsosrsnlr)
- [Part II. 정량 도구와 논문 지도](#part-ii-정량-도구와-논문-지도)
  - [3. Systolic Array와 Roofline Model](#3-systolic-array와-roofline-model)
  - [4. 핵심 논문 읽기 지도 — 연대와 개념 역할](#4-핵심-논문-읽기-지도--연대와-개념-역할)
  - [5. 온칩 buffering의 초기 대표 사례 — DianNao 계열](#5-온칩-buffering의-초기-대표-사례--diannao-계열)
- [Part III. CNN 가속 심화 기법](#part-iii-cnn-가속-심화-기법)
  - [6. PIM(Processing-in-Memory) — 장거리 operand 이동 줄이기](#6-pimprocessing-in-memory--장거리-operand-이동-줄이기)
  - [7. Fused-Layer·Cross-Layer — 중간 특징맵을 온칩에 유지](#7-fused-layercross-layer--중간-특징맵을-온칩에-유지)
  - [8. Sparse·Compression — 이동량과 연산량 줄이기](#8-sparsecompression--이동량과-연산량-줄이기)
- [Part IV. 현대 워크로드](#part-iv-현대-워크로드)
  - [9. Transformer/LLM — prefill·decode·attention·KV cache](#9-transformerllm--prefilldecodeattentionkv-cache)
- [Part V. 학습 닫기](#part-v-학습-닫기)
  - [10. 학습 로드맵과 자기 점검](#10-학습-로드맵과-자기-점검)
- [용어집](#용어집)
- [참고자료 전체 목록](#참고자료-전체-목록)

## Part I. 메모리 계층과 데이터 이동의 기본 원리

*저장 위치와 이동 경로를 구분하고, 재사용을 정량적으로 분석하는 기준을 마련한다. 이후 모든 장은 여기서 정의한 경계와 단위에 따라 계산한다.*

### 0. 개요 — 왜 NPU 메모리 계층과 데이터 재사용을 알아야 하는가

- **장점 키워드:** `DRAM traffic 감소` · `memory wall 완화` · `에너지 효율 향상`
- **단점·한계 키워드:** `온칩 저장공간 한계` · `데이터 이동 회계 복잡` · `workload 의존`

NPU(Neural Processing Unit, 신경망 연산에 특화된 전용 프로세서)나 DNN(Deep Neural Network, 심층 신경망) 가속기는 MAC 처리량만 늘려도 데이터 공급이 따라오지 않으면 성능이 오르지 않는다. 재사용이 낮은 workload에서는 연산 자체보다 **데이터를 어디서 어디로 옮기느냐**가 성능과 에너지를 지배한다. 요구 대역폭이 공급 대역폭을 넘으면 연산 유닛이 데이터를 기다리는 **memory wall**이 나타난다. 이를 수치로 보여주는 대표 예가 [Eyeriss ISCA 2016](https://eems.mit.edu/wp-content/uploads/2016/04/eyeriss_isca_2016.pdf)의 비용 모델이다. `200×`는 1장 [계층별 접근 에너지 모델](#계층별-접근-에너지-모델)의 조건부 예시값이다. 저장 위치와 이동 경로 구분은 1장 [저장 위치와 이동 경로 분리](#저장-위치와-이동-경로-분리)를 따른다.

#### 중심 명제

> **데이터 이동은 종종 MAC보다 비싸며, 멀고 큰 저장 계층을 접근할수록 비용이 커진다. 따라서 먼저 데이터 이동량과 재사용 정도를 정량화하고, Roofline으로 실제 병목을 확인해야 한다.**

#### 이 문서를 읽는 순서

```mermaid
flowchart TD
  subgraph P1["Part I. 메모리 계층과 데이터 이동의 기본 원리"]
    C0["0. 개요<br/>왜 이동이 비싼가?"] --> C1["1. 메모리 계층<br/>어디 두고 어떤 경로로?"] --> C2["2. 재사용·dataflow<br/>같은 값을 몇 번 쓰나?"]
  end
  subgraph P2["Part II. 정량 도구·논문"]
    C3["3. Systolic·Roofline<br/>compute냐 memory냐?"] --> C4["4. 논문 읽기 지도<br/>어느 논문이 뭘 답했나?"] --> C5["5. DianNao 계열<br/>buffer를 어떻게 나눴나?"]
  end
  subgraph P3["Part III. CNN 심화"]
    C6["6. PIM<br/>어느 경계를 안 넘나?"] --> C7["7. Fused-Layer<br/>중간맵을 온칩에 남기면?"] --> C8["8. Sparse<br/>0을 어떻게 건너뛰나?"]
  end
  subgraph P4["Part IV. 현대 워크로드"]
    C9["9. Transformer/LLM<br/>KV cache는 왜 커지나?"]
  end
  subgraph P5["Part V. 학습 닫기"]
    C10["10. 로드맵·자기 점검<br/>계산으로 확인했나?"]
  end
  P1 --> P2 --> P3 --> P4 --> P5
```

#### 핵심 출발 문헌

- [Eyeriss, ISCA 2016](https://eems.mit.edu/wp-content/uploads/2016/04/eyeriss_isca_2016.pdf) / [JSSC 2017](https://courses.cs.washington.edu/courses/cse550/21au/papers/CSE550.Eyeriss.pdf) — Row-Stationary dataflow를 제안한 companion paper 두 편, 계층별 접근 에너지 수치의 출처
- [Efficient Processing of DNNs: A Tutorial and Survey](https://arxiv.org/abs/1703.09039) — Proc. IEEE 2017, dataflow·재사용 taxonomy 표준 교과서
- [In-Datacenter Performance Analysis of a TPU](https://arxiv.org/abs/1704.04760) — ISCA 2017
- [MAESTRO](https://arxiv.org/abs/1805.02566) — MICRO 2019
- [Timeloop](https://accelergy.mit.edu/timeloop.pdf) — ISPASS 2019

*(위 순서는 학습 순서이며 인용 계보가 아니다 → 4장 [연대와 인용 계보 구분](#연대와-인용-계보-구분).)*

#### 체크포인트

1. Eyeriss의 `200×`는 모든 NPU에 통하는 상수인가, 조건부 예시값인가? 근거와 반례를 하나씩 들어라.
   <details><summary>정답</summary>

   조건부 예시값이며 보편 상수가 아니다. 구체 조건과 근거는 1장 [계층별 접근 에너지 모델](#계층별-접근-에너지-모델) 참조.
   </details>

2. 저장 위치와 이동 경로를 구분하는 이유는 무엇인가? 각 경계에서 어떤 조건이 성립해야 하는가?
   <details><summary>정답</summary>

   **선택한 경계**: RF·global buffer·DRAM 같은 저장 경계와, NoC·메모리 인터페이스 같은 이동 경로는 접근당 비용이 다르다. PE와 NoC는 연산·이동이지 저장이 아니므로 "메모리 계층"으로 묶으면 비용을 잘못 계산한다. **성립 조건**: 경계를 하나로 고정하고 그 경계에서 값 하나당 접근 횟수를 개별적으로 산정해야 `traffic`을 일관되게 비교할 수 있다.
   </details>

---

### 1. 메모리 계층 구조와 설계 원리 (RF·SRAM·DRAM/HBM + NoC)

- **장점 키워드:** `낮은 접근 에너지` · `데이터 재사용 확대` · `DRAM 대역폭 부담 완화`
- **단점·한계 키워드:** `SRAM 면적·누설전력` · `bank/port 충돌` · `계층 관리 복잡도`

> **사전지식**: 이 장부터 필터(filter)·ifmap·슬라이딩 윈도우·feature map 등 CNN 기초 용어를 바로 사용한다. 모른다면 먼저 [CNN 요약 (taewan.kim)](http://taewan.kim/post/cnn/)을 읽고 오자.

#### 왜 필요한가

0장의 중심 명제를 정확히 다루려면 먼저 **저장 위치**와 **이동 경로**를 분리해야 한다. 어디에 값을 두는지(저장)와 그 값을 어떤 길로 옮기는지(이동)는 접근당 비용이 다른 별개의 축이기 때문이다.

#### 저장 위치와 이동 경로 분리

| 구분 | 구성 요소 | 역할 |
|---|---|---|
| 저장 | PE 내부 RF/accumulator | 용량은 작지만 MAC과 가장 가까운 operand·psum 저장 |
| 저장 | 온칩 global buffer/scratchpad SRAM | 여러 PE가 공유하는 tile 저장; 보통 소프트웨어나 하드웨어 스케줄러가 명시적으로 관리 |
| 저장 | 오프칩 DRAM/HBM | 모델·activation의 backing store; 크지만 칩 밖 접근이 비쌈 |
| 이동 | PE local link·NoC | PE 사이 forwarding·multicast·reduction 및 SRAM↔PE 전송 |
| 이동 | 메모리 컨트롤러·패키지 I/O | 온칩 SRAM과 DRAM/HBM 사이 전송 |

PE(Processing Element)는 MAC과 작은 로컬 저장소를 포함하는 **연산 유닛**이고, NoC는 값을 나르는 **통신망**이다. 따라서 "RF → PE → Buffer → DRAM"을 모두 메모리 계층이라고 부르는 것은 부정확하다. 이 문서에서는 저장 계층을 `RF/accumulator → 온칩 SRAM → 오프칩 DRAM/HBM`으로, 그 사이의 데이터 이동 경로를 `local link/NoC → memory interface`로 나누어 다룬다.

> **저장 위치와 접근 경계는 별개의 축이다. DRAM 접근은 저장(backing store)과 오프칩 이동을 동시에 동반하므로, DRAM을 "순수 저장소"나 "순수 경로" 어느 한쪽으로 단순화하지 않는다.**

```mermaid
flowchart TD
  A[("DRAM/HBM<br/>backing store")] -->|"memory interface"| B[("온칩 SRAM<br/>global buffer")]
  B -->|"NoC: multicast·forward"| C[("PE-local RF")]
  C -->|"RF read"| D["MAC array(연산)"]
  style A fill:#f59e0b,color:#fff
  style B fill:#93c5fd,color:#1e293b
  style C fill:#2563eb,color:#fff
  style D fill:#1d4ed8,color:#fff
```

*(타원형 노드 = 저장 위치, 화살표 = 이동 경로. 화살표 라벨은 어느 경계를 넘는지를 가리킨다. DRAM 행처럼 저장과 오프칩 이동을 동시에 동반하는 경우도 있다.)*

#### 비유로 이해하기 — 요리사의 재료 창고

메모리 계층이 왜 여러 단인지는 요리사가 재료를 꺼내오는 거리로 생각하면 직관적이다.

- **손에 쥔 재료(RF)**: 바로 쓰지만 양이 적다.
- **옆 도마에서 건네받기(PE local link/NoC)**: 저장고가 아니라 이웃이 가진 재료를 짧은 경로로 전달받는 과정이다.
- **주방 선반(buffer)**: 몇 걸음 거리라 느리지만 많이 쌓인다.
- **동네 밖 대형 창고(DRAM/HBM)**: 가장 멀지만 backing capacity 역할을 한다.

잘 돌아가는 주방은 자주 쓰는 재료를 창고에서 **한 번만** 실어와 손과 선반에서 여러 번 재사용해 트럭 왕복을 줄인다. NPU 메모리 계층 설계의 본질도 이와 같다.

#### 계층별 접근 에너지 모델

Eyeriss ISCA 2016의 분석에 사용된 정규화 비용은 다음과 같다. 이 값은 Eyeriss 칩에서 네 항목을 모두 직접 측정한 보편 상수가 아니라, **상용 65nm 공정에서 추출한 접근당 비용 모델**이다. 비트폭·메모리 크기·공정·배선이 달라지면 값도 달라진다.

| 항목 | 종류 | 상대 에너지 | 이 모델에서의 의미 |
|---|---|---:|---|
| **RF** | 저장 접근 | **1×** | 약 `0.5 kB`급 PE 로컬 RF 접근 (원문 표기) |
| **Array / inter-PE** | 이동 | **2×** | 배열 내 전달과 관련 FIFO 비용 |
| **Global Buffer** | 저장 접근 | **6×** | `>100 kB`급 온칩 SRAM과 관련 FIFO 접근 (원문 표기) |
| **DRAM** | 저장+오프칩 이동 | **200×** | DRAM 및 오프칩 인터페이스 접근 |

*(출처: [Eyeriss, ISCA 2016](https://eems.mit.edu/wp-content/uploads/2016/04/eyeriss_isca_2016.pdf) / [JSSC 2017](https://courses.cs.washington.edu/courses/cse550/21au/papers/CSE550.Eyeriss.pdf). 용량은 원문 Table IV의 `kB` 표기를 그대로 쓴다.)*

> 표의 각 행은 동일한 "16-bit 값 하나의 참조 접근"을 비교하는 모델이다. 예를 들어 9개 weight를 읽으면 접근 9회로 계산해야 하며, 9개를 한 묶음으로 보고 `200×`를 한 번만 더하면 틀린다.

값이 이 순서와 폭으로 벌어지는 이유는 **더 큰 array의 wordline/bitline과 주변회로를 구동하고 더 긴 배선·I/O를 지날수록 에너지가 커진다**는 점으로 설명된다. DRAM cell 자체는 SRAM cell보다 단순하므로 "cell이 복잡해서 비싸다"는 설명은 맞지 않는다. RF는 PE 바로 옆 짧은 배선이라 가장 저렴하고, inter-PE 전달은 오프칩 I/O보다 짧지만 router·FIFO·배선 비용이 남으며, buffer는 큰 SRAM의 capacitance와 주변회로 때문에 RF보다 비싸고, DRAM은 memory array 접근에 package/board I/O가 더해진다. HBM이나 on-package memory는 거리·대역폭이 달라 같은 `200×`를 그대로 쓰지 않는다.

계층별 이동 에너지의 1차 근사는 다음처럼 쓸 수 있다.

```text
E_move ≈ Σ_l N_l × e_l
N_l: 경계 l에서 이동하거나 접근한 동일 폭의 값 개수
e_l: 그 경계의 값 1개당 에너지
```

정확한 모델은 read/write, bit width, multicast fan-out, hop 수, SRAM 크기를 따로 구분한다. 여기서는 먼저 `N_l`을 정확히 산정하는 습관에 집중한다. 큰 SRAM은 spill을 막지만 면적·누설 전력·긴 배선·bank 충돌 비용을 늘리므로 "클수록 항상 좋다"는 뜻은 아니다.

#### 공통 CONV 트래픽 예제

이후 장에서도 다음 작은 CONV를 공통 예제로 사용한다.

| 표기 | 정식 의미 | 이 예제에서의 값과 해석 |
|---|---|---|
| `N` | batch size(배치 크기) | `1`: 한 번에 input 1개를 처리한다. 위 에너지 식의 경계별 접근 횟수 `N_l`과는 다른 기호다. |
| `C` | input channel 수 | `1`: input channel이 1개이고, 각 kernel의 깊이도 1이다. |
| `K` | output channel 수, 즉 kernel/filter 수 | `2`: 서로 다른 kernel 2개가 output channel 2개를 만든다. |
| `H`, `W` | input의 height(높이), width(너비) | 각각 `5`: input의 공간 크기는 `5×5`다. 여기서 `W`는 너비이며, 아래 loop nest의 weight tensor `W[k,c,r,s]`와는 문맥으로 구분한다. |
| `R`, `S` | kernel의 height(높이), width(너비) | 각각 `3`: kernel의 공간 크기는 `3×3`다. |
| `stride` | kernel을 한 번에 이동하는 칸 수 | `1`: 가로와 세로 모두 한 칸씩 이동한다. |
| `padding` | input 가장자리에 덧붙이는 0의 칸 수 | `0`: 가장자리에 0을 덧붙이지 않는다. |
| `P`, `Q` | output의 height(높이), width(너비) | 각각 `3`: output channel 하나의 공간 크기는 `3×3`이다. |
| `INT16(2B)` | 16-bit 정수, 원소당 2 byte | input과 weight 원소 하나의 자료형과 크기다. `1B=8bit`이므로 `16bit=2B`다. |
| `INT32(4B)` | 32-bit 정수, 원소당 4 byte | 최종 output 원소 하나의 자료형과 크기다. `32bit=4B`다. |
| `MAC` | Multiply-Accumulate(곱셈-누산) | input과 weight를 한 번 곱하고 그 결과를 기존 누적값에 한 번 더하는 연산이다. |
| `ops` | operations(개별 연산 횟수) | 이 문서에서는 곱셈 1회와 덧셈 1회를 따로 세어 `1 MAC=2 ops`로 계산한다. |

이 예제는 가로·세로에 같은 stride와 padding을 사용하므로 output 크기는 다음과 같다. `floor(x)`는 계산 결과 `x`의 소수점 이하를 버리는 함수이고, `shape`는 tensor의 축별 크기를 순서대로 적은 것이다.

```text
P = floor((H + 2·padding - R) / stride) + 1
  = floor((5 + 2·0 - 3) / 1) + 1 = 3
Q = floor((W + 2·padding - S) / stride) + 1
  = floor((5 + 2·0 - 3) / 1) + 1 = 3

input shape  = [N, C, H, W] = [1, 1, 5, 5] → 25개 INT16 원소
weight shape = [K, C, R, S] = [2, 1, 3, 3] → 18개 INT16 원소
output shape = [N, K, P, Q] = [1, 2, 3, 3] → 18개 INT32 원소

output 원소 수       = N·K·P·Q = 1·2·3·3 = 18
output 원소당 MAC 수 = C·R·S = 1·3·3 = 9
전체 MAC 수          = N·K·P·Q·C·R·S
                     = 1·2·3·3·1·3·3 = 162 MAC
전체 ops 수          = 162 MAC × 2 ops/MAC = 324 ops
```

각 tensor를 DRAM에서 한 번만 읽고 최종 output을 한 번만 쓴다는 이상적 하한은 input `N·C·H·W×2B = 25×2B = 50B`, weight `K·C·R·S×2B = 18×2B = 36B`, output `N·K·P·Q×4B = 18×4B = 72B`, 합계 **158B**다. 따라서 이 경계에서의 이상적 연산강도(OI, Operational Intensity)는 `324 ops / 158B ≈ 2.05 ops/B`다. 실제 구현은 tile 재로드·정렬·write-allocate·psum spill 때문에 더 많은 byte를 옮길 수 있다.

weight만 따로 보면 18개 weight 각각이 9개 출력 위치에서 쓰인다.

- **DRAM: 재사용 없음**: `18 weights × 9 positions = 162`개의 16-bit weight read = **324B**
- **온칩: 재사용 실현**: 각 weight를 DRAM에서 한 번만 읽음 = `18 × 2B` = **36B**
- **결과**: weight의 `DRAM traffic`은 정확히 **9× 감소**한다. 65nm 예시 에너지로 weight의 DRAM 항목만 비교하면 `162×200` 대 `18×200`이며(역시 9×), RF·NoC 비용은 별도 항목으로 더해야 한다.

#### Tiling이란? — 큰 연산을 온칩에 맞게 나누기

**Tiling(타일링, 또는 blocking)**은 큰 tensor·행렬과 반복문의 계산 범위를 작은 **tile(타일, 블록)**로 나누어 처리하는 기법이다. NPU의 RF와 SRAM은 빠르지만 전체 layer의 input·weight·output을 모두 담기에는 작다. 따라서 현재 계산에 필요한 조각만 DRAM에서 SRAM/RF로 가져오고, 그 조각을 여러 MAC에서 재사용한 뒤 다음 조각으로 교체한다.

![행렬 A의 활성 행 tile과 행렬 B의 활성 열 tile을 K 방향으로 순회하며 행렬 C의 목표 tile에 누적하는 tiled matrix multiplication 그림](assets/tiled-matrix-multiplication-nvidia.png)

*그림: Jinman Xie·Qiqi Xiao, [「How to Write High-Performance Matrix Multiply in NVIDIA CUDA Tile」](https://developer.nvidia.com/blog/how-to-write-high-performance-matrix-multiply-in-nvidia-cuda-tile/), NVIDIA Technical Blog, Figure 1, 2026-01-14 게시, 2026-08-12 확인. GPU용 도판을 tiling 원리 설명에 사용했으며 저작권은 원작성자에게 있다.*

그림에서 `C(i,j)`는 지금 계산 중인 출력 tile이고, `A(i,k)`와 `B(k,j)`는 그 출력에 기여하는 두 입력 tile이다. `k` 방향의 tile 쌍을 바꾸어 가며 다음처럼 누적한다.

```text
C(i,j) = C(i,j) + A(i,k) × B(k,j)
```

예를 들어 `4×4` 행렬을 `2×2` tile로 나누면 각 행렬은 네 조각이 된다. 왼쪽 위 출력 tile은 `C00 = A00×B00 + A01×B10`으로 계산한다. 이때 `C00`의 psum을 RF/SRAM에 유지하고, 가져온 `A`·`B` tile을 여러 MAC에 재사용하면 매 원소를 곱할 때마다 DRAM을 다시 읽지 않아도 된다. 전체 `4×4` GEMM의 수학적 일은 여전히 `4³=64 MAC`이므로, tiling의 핵심은 **연산 수 감소가 아니라 장거리 데이터 이동 감소**다.

NPU에서는 보통 `큰 tensor(DRAM) → tile(SRAM) → 더 작은 subtile(RF) → MAC`처럼 여러 단계로 tiling한다. [Cornell의 array blocking 설명](https://cvw.cac.cornell.edu/code-optimization/cache-considerations/array-blocking)은 필요한 세 행렬 block이 빠른 메모리에 함께 들어가면 재로드를 줄일 수 있다고 설명하고, [NVIDIA CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-in-matrix-multiplication-c-ab)는 global memory에서 tile을 shared memory로 한 번 읽어 중복 전송을 피하는 예를 보여준다. GPU의 shared memory는 NPU와 구조가 같다는 뜻은 아니지만, **작은 가까운 메모리에서 tile을 재사용한다**는 원리는 같다.

- **장점 키워드:** `DRAM traffic 감소` · `데이터 지역성 향상` · `OI 증가` · `PE 병렬 배치`
- **단점·한계 키워드:** `tile 크기 탐색` · `너무 작으면 reload 증가` · `너무 크면 SRAM 초과·spill` · `경계 tile 활용률 저하` · `CONV halo 중복`

따라서 tile은 작을수록 좋은 것이 아니다. 너무 작으면 같은 input·weight를 여러 tile에서 다시 읽고 제어 횟수도 늘며, 너무 크면 SRAM/RF에 들어가지 않아 psum spill이 발생한다. 실제 tile 크기는 tensor shape, SRAM/RF 용량, PE 배열 크기, NoC multicast, dataflow와 함께 정해야 한다.

#### 요약

메모리 시스템 설계는 "용량·대역폭·접근 에너지·면적" 사이에서 자주 쓰는 데이터를 가까운 저장소에 두고, 짧은 경로로 공유해 `DRAM traffic`을 억제하는 문제다. 이후의 dataflow와 tiling은 "무엇을 어느 저장소에 얼마나 오래 두고, 어떤 경로로 누구에게 전달할지"를 정한다.

#### 체크포인트

1. 공통 CONV에서 weight의 `DRAM traffic`이 `9×` 줄어드는 과정을 식·단위와 함께 재현하라. 어느 경계에서 산정한 값인가?
   <details><summary>정답</summary>

   **식**: `DRAM: 재사용 없음` = `18 weights × 9 positions × 2 B = 324 B`, `온칩: 재사용 실현` = `18 × 2 B = 36 B`. **비율**: `324 / 36 = 9×`. **단위·경계**: byte 단위이며 산정 대상은 `DRAM traffic`(DRAM 경계를 넘는 weight read)이다. RF·NoC 접근은 이 값에 포함되지 않는다.
   </details>

2. 9개 weight를 읽는 비용에 `200×`를 한 번만 적용하면 왜 틀리는가?
   <details><summary>정답</summary>

   **선택한 경계**: DRAM 접근 경계. **성립 조건**: `200×`는 "16-bit 값 하나의 DRAM 참조 접근" 비용으로 정규화된 값이다. weight 9개를 읽으면 접근이 9회이므로 `9 × 200×`로 계산해야 한다. 여러 값을 한 묶음으로 보고 `200×`를 한 번만 더하면 접근 횟수를 과소평가한다.
   </details>

---

### 2. 데이터 재사용과 데이터플로우 Taxonomy (WS·OS·RS·NLR)

- **장점 키워드:** `weight/input/psum 이동 감소` · `PE 병렬성 활용` · `경계별 traffic 최적화`
- **단점·한계 키워드:** `layer shape 의존` · `mapping·tiling 탐색 비용` · `데이터 종류별 상충`

CONV의 weight·input activation·psum은 여러 MAC에서 다시 쓰일 **잠재력**이 있다. 그러나 알고리즘에 재사용 기회가 있다는 것과, 실제 하드웨어가 RF·SRAM·NoC에서 그 기회를 실현한다는 것은 다르다. 이를 구분하려면 먼저 연산의 루프를 본다.

```text
for n, k, p, q:                 # output 원소 선택
    psum = 0
    for c, r, s:                # reduction
        psum += W[k,c,r,s] * I[n,c,p+r,q+s]
    O[n,k,p,q] = psum
```

같은 수학이라도 루프 순서를 바꾸고, 일부 루프를 PE들에 공간적으로 펼치고, tensor가 특정 저장소를 우회하게 할 수 있다. **dataflow**는 이 loop ordering·tiling·spatial unrolling·storage bypass를 묶은 실행 매핑이다. WS·OS·RS·NLR은 유용한 약칭이지만 전체 매핑을 모두 설명하지는 않는다. ([Sze et al. 2017](https://arxiv.org/abs/1703.09039), [MAESTRO](https://arxiv.org/abs/1805.02566), [Timeloop](https://accelergy.mit.edu/timeloop.pdf))

#### reuse 인수 정의

1장 [공통 CONV 트래픽 예제](#공통-conv-트래픽-예제)의 shape를 그대로 사용해 논리적 사용 횟수를 산정한다.

| Tensor | 서로 다른 값 | 총 논리적 사용/갱신 | 이론적 재사용 기회 |
|---|---:|---:|---|
| weight `W` | 18 | 162 reads | weight당 9개 출력 위치에서 사용 → 평균 9회 |
| input `I` | 25 | 162 reads | 두 output channel과 겹치는 window에서 사용 → 평균 6.48회, 위치별로 다름 |
| output/psum `O` | 18 | 162 updates | output마다 9 MAC 동안 같은 psum 갱신 |

경계 `l`에서 tensor `t`의 평균 재사용 인수는 다음처럼 정의한다.

```text
reuse(t, l) = logical_uses(t) / accesses(t, l)
```

예를 들어 weight를 DRAM에서 18회 읽어 162 MAC에 쓰면 DRAM 경계의 평균 재사용은 `162/18=9`다. 같은 weight를 RF 용량 부족으로 **RF 상위 경계에서 총 세 번 load(재로드 두 번)**하면 그 경계 접근은 54회가 되고 재사용은 `162/54=3`으로 낮아진다. 재사용과 희소성은 다른 축이다 → 8장 [재사용과 희소성 구분](#재사용과-희소성-구분).

#### 시간적 재사용과 공간적 재사용

- **시간적 재사용(temporal reuse)**: 같은 PE/저장소가 한 값을 여러 cycle 보유하며 반복해서 읽는다. 예: 한 weight를 RF에 두고 여러 output 위치에 사용.
- **공간적 재사용(spatial reuse)**: 한 번 가져온 값을 같은 시점 또는 연속 시점에 여러 PE가 공유한다. multicast는 여러 PE에 동시에, forwarding은 이웃 PE에 순차적으로 전달한다.

```mermaid
flowchart TD
  V["한 값<br/>(weight/input)"] --> T["시간적 재사용<br/>같은 PE가 여러 cycle 반복 read"]
  V --> S["공간적 재사용<br/>여러 PE가 공유"]
  S --> M["multicast<br/>여러 PE에 동시 전달"]
  S --> F["forwarding<br/>이웃 PE에 순차 전달"]
```

#### stationary의 상대성

`stationary`는 "레이어 전체에서 절대 움직이지 않는다"는 뜻이 아니다. **어느 계층에서 어떤 loop가 실행되는 동안 이동을 피하는가**를 줄여 부르는 말이다. tile이 끝나면 교체될 수 있고, 같은 tensor라도 RF에서는 이동하지만 global buffer에서는 재사용될 수 있다.

#### WS OS RS NLR 매핑 표

| Dataflow | 주로 RF에서 줄이는 이동 | 다른 계층에서 활용 가능한 재사용 | 대표 대가 |
|---|---|---|---|
| **WS** (Weight-Stationary) | 선택한 weight tile의 재로드 | input multicast, array/GB의 psum reduction·buffering | psum·input 이동이 커질 수 있고 layer shape에 따라 활용률 저하 |
| **OS** (Output-Stationary) | reduction loop 동안 psum read/write | weight·input은 RF/array/GB에서 별도 재사용 가능 | output 병렬화 모양에 따라 input·weight 공급 대역폭 증가 |
| **RS** (Row-Stationary) | 1D convolution primitive 안에서 filter row·sliding input 재사용, psum 누산 | logical PE set 사이의 filter/input 공유와 psum reduction | mapping·folding·NoC 제어가 복잡하며 이득은 layer/resource 의존 |
| **NLR** (No-Local-Reuse) | RF 재사용을 의도적으로 사용하지 않음 | 큰 global buffer, activation multicast, inter-PE psum accumulation | PE 면적은 단순해지나 `global-buffer traffic`·array traffic 증가 |

NLR은 "아무 재사용도 없다"는 뜻이 아니라 **PE RF 수준의 재사용이 없다**는 뜻이다. Eyeriss의 정의에서도 inter-PE input reuse와 psum accumulation은 남는다. 반대로 WS라고 input·psum 재사용이 반드시 0인 것도 아니다. 구체적 접근 횟수는 이름만으로 계산할 수 없고 tile 크기·loop order·PE 수·NoC multicast/reduction 지원이 필요하다.

#### RS를 사이클 그림보다 안전하게 이해하기

[Eyeriss](https://eems.mit.edu/wp-content/uploads/2016/04/eyeriss_isca_2016.pdf)의 RS는 "세 PE가 매 cycle 대각 input을 받고 psum을 위로 올린다"는 고정 회로가 아니다. 다음의 **논리적 매핑**을 실제 PE 배열 크기에 맞게 접어(folding) 실행한다.

```mermaid
flowchart LR
  A["2D CONV"] --> B["1D primitive로 분해<br/>filter row × input row"]
  B --> C["한 PE의 RF에서<br/>sliding-window temporal reuse"]
  C --> D["logical PE set에서<br/>filter/input 공유 + psum reduction"]
  D --> E["물리 PE 수·RF/GB 용량에 맞춰<br/>folding·mapping"]
```

한 1D primitive는 filter row와 input row를 처리해 psum row를 만들고, 여러 primitive를 logical PE set으로 묶어 배열 수준의 filter/input reuse와 psum accumulation을 실현한다. layer shape와 물리 배열이 다르면 logical mapping을 시간적으로 접으므로 실제 cycle trace와 접근 횟수도 달라진다. 따라서 RS의 핵심은 특정 화살표 방향을 외우는 것이 아니라, **RF·array·global buffer 전부의 이동 비용을 함께 최소화하도록 1D primitive를 배치한다**는 점이다.

#### 체크포인트

1. 공통 CONV에서 weight를 RF 상위 경계에서 총 세 번 load(재로드 두 번)할 때 그 경계의 `reuse(W, l)`을 구하라.
   <details><summary>정답</summary>

   **식**: `reuse(t, l) = logical_uses / accesses`. 논리적 사용은 `162`, RF 상위 경계 접근은 `18 weights × 3 loads = 54`. **결과**: `162 / 54 = 3`. **경계**: RF 상위(예: global buffer→RF) 경계의 재사용이며, DRAM 경계에서 18회만 읽는 경우의 `162/18=9`와는 다른 경계의 값이다.
   </details>

2. NLR(No-Local-Reuse)을 "재사용이 전혀 없다"로 읽으면 왜 오해인가?
   <details><summary>정답</summary>

   **선택한 경계**: PE의 RF 경계. **성립 조건**: NLR은 RF 수준의 로컬 재사용을 의도적으로 쓰지 않는다는 뜻일 뿐, 상위 경계의 재사용은 남는다. Eyeriss 정의에서도 inter-PE input reuse와 psum accumulation은 유지된다. 즉 "재사용 없음"은 특정 경계(RF)에 한정된 서술이지 모든 경계에 대한 주장이 아니다.
   </details>

---

## Part II. 정량 도구와 논문 지도

### 3. Systolic Array와 Roofline Model

- **장점 키워드:** `PE 이웃 전달` · `shared-SRAM 접근 감소` · `memory/compute 병목 분류`
- **단점·한계 키워드:** `pipeline fill/drain` · `행렬 shape에 따른 PE 미활용` · `Roofline은 상한만 제시`

#### 3.1 왜 필요한가

MAC마다 shared SRAM을 따로 읽는 구조는 port를 많이 쓰고 배선이 길어진다. Systolic array는 operand와 partial sum(psum)을 규칙적인 박자로 이웃 PE에 넘겨 shared storage 접근 일부를 local communication으로 바꾼다. Roofline은 이 변환 뒤에도 남는 병목이 메모리인지 연산인지 판정하는 상한 모델이다. Systolic·dataflow·Roofline은 서로 다른 축이라 어느 하나가 다른 것을 함의하지 않는다 — 세 축의 독립성은 이 장 끝의 표에서 정리한다. taxonomy 표는 2장 [WS OS RS NLR 매핑 표](#ws-os-rs-nlr-매핑-표)에 있다.

#### 3.2 Systolic Array — 이웃 전달로 shared read 줄이기

가장 단순한 2×2 GEMM `C=A×B`의 output-stationary 예를 보자. 각 `PE(i,j)`는 `C[i,j]` psum을 로컬 accumulator에 둔다. `A[i,k]`는 동쪽으로, `B[k,j]`는 남쪽으로 전달되고, `k=0,1` 두 단계 동안 각 PE가 누산한다.

```mermaid
flowchart TB
    A0["A row 0"] --> P00["PE(0,0)<br/>C00"] --> P01["PE(0,1)<br/>C01"]
    A1["A row 1"] --> P10["PE(1,0)<br/>C10"] --> P11["PE(1,1)<br/>C11"]
    B0["B col 0"] --> P00 --> P10
    B1["B col 1"] --> P01 --> P11
```

##### 외부 그림으로 한 번 더 보기

아래 그림은 같은 2×2 Systolic Array에서 `A`의 원소가 왼쪽에서 오른쪽으로, `B`의 원소가 위에서 아래로 이동하는 모습을 입력 순서와 함께 보여 준다. 앞쪽의 `0`은 서로 곱해야 할 원소가 같은 PE에 같은 시점에 도착하도록 입력 시간을 엇갈리게 만드는 pipeline fill 구간을 나타낸다.

![2×2 Systolic Array에서 행렬 A의 원소는 왼쪽에서 오른쪽으로, 행렬 B의 원소는 위에서 아래로 PE 사이를 이동하는 외부 설명 그림](assets/systolic-array-2x2-tistory.png)

*출처: LCK, [「On-Device AI — Systolic array 이해하기」](https://deep-learning00.tistory.com/27?pidx=1), 2025-01-07 게시, 2026-08-12 확인. 외부 도판을 학습 목적으로 함께 표시했으며 저작권은 원작성자에게 있다.*

같은 `A[i,k]`는 두 열의 PE가, 같은 `B[k,j]`는 두 행의 PE가 함께 쓴다. psum은 reduction이 끝날 때까지 PE에 남아 shared read/write를 피한다. 배열이 가득 찬 steady state에서도 **총 MAC 수는 배열 크기 N²이 아니다** — 총 일은 행렬 크기로 정해지고, 실제 시간에는 pipeline fill/drain·tile 경계·배열 미사용 칸이 더해진다. WS variant는 weight tile을 array에 미리 배치하고 activation·psum을 흘리며, OS variant는 위 예처럼 psum을 고정한다. 어느 쪽이 유리한지는 matrix shape·batch·RF/accumulator 용량·NoC 방향·reduction 지원에 달려 있다.

##### TPU v1 — systolic 구조의 실사례

[TPU v1 논문](https://arxiv.org/abs/1704.04760)의 Matrix Multiply Unit이 이 systolic 구조의 실사례다. 256×256=65,536개 8-bit MAC가 700 MHz로 동작해 peak MAC rate는 `45.8752 TMAC/s`이고, 1 MAC을 2 ops로 환산하면 peak는 `91.7504≈92 TOPS(Tera Operations Per Second, 2 ops/MAC)`다. weight는 8 GiB off-chip Weight Memory에서 Weight FIFO를 거쳐 위쪽에서 preload되고, 64 KiB weight tile와 double buffer가 array 앞에 놓인다. activation은 24 MiB Unified Buffer에서 들어오고 결과는 4 MiB accumulator에 모인다.

stationary의 상대성은 2장 [stationary의 상대성](#stationary의-상대성) 참조. TPU 자신의 ridge는 weight-memory bandwidth `34 GB/s`로 peak MAC rate를 나눈 값이다: `45.8752×10^12/34×10^9=1,349.27≈1,350 MAC(=논문 operation)/B`다. 여기서는 MAC 한 회를 논문의 "operation" 한 단위로 취급한다. 같은 배열을 2 ops/MAC로 환산하면 `2,698.5 ops/B`로 달라지므로 92 TOPS의 ops convention과 그대로 비교할 수 없다. 분모도 이 장의 DRAM Roofline과 달리 weight-memory fetch 경계다.

#### Roofline 상한 해석

[원 Roofline 논문](https://escholarship.org/uc/item/5tz795vq)은 off-chip traffic과 peak compute를 연결한다. NPU에 적용할 때는 정수 연산도 포함하도록 ops로 확장하되, 분자·분모의 정의를 끝까지 유지한다.

```text
OI_L = 총 연산량 [ops] / 경계 L을 지난 데이터 [Byte]
Ridge_L = Peak Compute [ops/s] / Peak Bandwidth_L [Byte/s]
달성 가능 성능 ≤ min(Peak Compute, OI_L × Peak Bandwidth_L)
```

이 식은 **연산기와 메모리 중 더 낮은 성능 한계가 전체 성능의 상한을 결정한다**는 뜻이다. `OI_L × Peak Bandwidth_L`은 경계 `L`에서 메모리가 데이터를 공급해 만들 수 있는 최대 성능이고, `min(...)`은 이 값과 연산기의 최대 성능 중 작은 값을 고른다. `≤`를 쓰는 이유는 PE 미사용이나 pipeline 지연 등으로 실제 성능이 그 상한보다 낮을 수 있기 때문이다.

예를 들어 peak compute가 `1,000 GOPS`, DRAM bandwidth가 `100 GB/s`, DRAM 기준 OI가 `4 ops/B`이면 메모리 쪽 상한은 `4 × 100 = 400 GOPS`다. 따라서 달성 가능 성능은 `min(1,000, 400) = 400 GOPS` 이하이며, 이 경우에는 메모리의 데이터 공급 속도가 병목인 **memory-bound**다.

`L`은 DRAM↔chip, global buffer↔PE, RF↔MAC 중 하나이며, 서로 다른 경계의 OI를 같은 ridge와 비교해서는 안 된다. Roofline은 dependency·bank conflict·pipeline bubble·instruction overhead를 생략한다. 그래서 이 모델의 값은 **예측(prediction)이 아니라 상한(upper bound)**이다 — 실제 성능이 이 선 아래 어딘가에 있으리라는 보장만 줄 뿐, 이 선 위로 올라간다는 보장은 아니다. OI가 ridge보다 낮으면 memory-bound 상한, 높으면 compute-bound 상한이라고만 판정하고 "이 kernel은 정확히 이 GOPS(Giga Operations Per Second, 초당 10억 회 연산)로 돈다"는 예측으로는 읽지 않는다. 정밀도 축소·tiling·SRAM 확대 같은 최적화를 적용한 뒤에는 OI와 ridge를 **둘 다 다시 계산**해야 새 상한이 나온다.

#### 계산 예제 — 64×64 GEMM의 tiling 전후

peak 1 TOPS, DRAM bandwidth 100 GB/s인 가상의 NPU를 생각하자. 같은 decimal 단위를 쓰면 ridge point는 다음과 같다.

```text
Ridge = 1×10^12 ops/s ÷ 100×10^9 Byte/s = 10 ops/B
```

`C=A×B`, A와 B는 64×64 INT8, C는 64×64 INT32이고(1 MAC=2 ops, 학습 계약), C의 psum은 최종 write까지 온칩에 둔다.

```text
총 연산 = 2 × 64³ = 524,288 ops

재사용 없음(지정 no-reuse baseline traffic):
  매 MAC마다 A와 B를 DRAM read = 2 × 64³ = 524,288B
  최종 C write                   = 64² × 4 = 16,384B
  합계                           = 540,672B
  OI                             = 524,288/540,672 = 32/33 ≈ 0.9697(0.969697) ops/B

이상적 tiled traffic:
  A read + B read + C write      = 4,096 + 4,096 + 16,384 = 24,576B
  OI                             = 524,288/24,576 = 64/3 ≈ 21.3333 ops/B
```

이 baseline은 "가능한 최댓값"이 아니라 A/B를 매 MAC마다 다시 읽고 C psum만 온칩에 두는 조건으로 **지정한 값**이다. spill·불필요한 재읽기·alignment 오버헤드가 더해지면 실제 traffic은 이 값을 넘을 수 있다. no-reuse의 상한은 `0.97×100 GB/s≈97 GOPS`로 memory-bound이고, 이상적 tiled의 bandwidth roof는 `2.13 TOPS`로 1 TOPS compute roof에 막힌다. 현실의 tile 재로드와 utilization을 넣으면 21.33 ops/B보다 낮아질 수 있으므로, tiling이 항상 compute-bound 전환을 보장하지는 않는다.

```mermaid
flowchart TD
    S["경계 L과 ops 정의 고정"] --> O["OI_L와 Ridge_L 계산"]
    O --> R{"OI_L < Ridge_L?"}
    R -->|"예"| M["memory-bound 상한<br/>traffic·layout·reuse·bandwidth 점검"]
    R -->|"아니오"| C["compute-bound 상한<br/>utilization·pipeline·연산 처리량 점검"]
    M --> Q["최적화 후 byte와 OI 재계산"]
    C --> Q
```

#### 세 직교 축 한눈에 보기

| 축 | 무엇을 규정하는가 | 서로 독립인 이유 |
|---|---|---|
| **Systolic** | PE 사이 통신 topology와 시간 스케줄 | WS/OS 어느 dataflow와도 결합 가능 |
| **Dataflow(WS/OS/RS)** | tensor·loop를 저장소·PE·시간에 배치하는 규칙 | broadcast bus처럼 systolic이 아닌 배열에도 적용 가능 |
| **Roofline** | 선택한 경계의 byte와 peak compute/bandwidth로 정하는 성능 상한 | systolic 여부·dataflow 종류와 무관하게 같은 식으로 계산 |

#### 체크포인트

1. peak 3 TOPS, DRAM bandwidth 150 GB/s인 장치에서 OI가 15 ops/B인 kernel의 ridge와 병목 분류, 성능 상한은?

<details><summary>정답</summary>

ridge=`3×10^12/150×10^9=20 ops/B`. OI 15는 ridge(20)보다 작으므로 DRAM 경계 기준 memory-bound이고 상한은 `15×150 GB/s=2,250 GOPS=2.25 TOPS`다.

</details>

2. systolic array가 가득 찬 steady state에서도 "총 MAC 수는 배열 크기 N²"이라고 말할 수 없는 이유는?

<details><summary>정답</summary>

N²은 한 순간에 동시 실행 가능한 MAC **용량**(capacity 경계)일 뿐이다. 총 MAC 수는 행렬 크기(예: N³)로 정해지는 **총 일**의 경계이고, 실제 완료 시간에는 pipeline fill/drain과 tile 경계·배열 미사용 칸이 더해지므로 두 경계를 같은 수로 놓으면 안 된다.

</details>

---

### 4. 핵심 논문 읽기 지도 — 연대와 개념 역할

- **장점 키워드:** `개념 비교` · `근거 추적` · `설계공간 이해`
- **단점·한계 키워드:** `공정·정밀도·baseline 불일치` · `인용 계보 오해` · `결과 일반화 위험`

#### 연대와 인용 계보 구분

Eyeriss·Sze 서베이·TPU v1·MAESTRO·Timeloop은 이 주제를 배우는 데 유용하지만, 한 편이 다음 편을 낳은 단일 혈통은 아니다. TPU는 2015년부터 배치됐고 논문은 2017년에 공개됐으므로, 2017년 Sze 서베이에서 파생됐다고 그리면 역사적으로 맞지 않는다. 연도가 가깝다는 사실만으로 영향·인용 관계를 추정하지 않는다 — 직접 계승을 주장하려면 해당 논문의 related work와 citation을 따로 확인해야 한다. 이 장이 다섯 편을 배열하는 순서는 **학습자가 비교할 개념 역할과 연대**이지, 인용 계보가 아니다.

#### 연도별 발전 그래프

아래 그래프는 대표 논문을 연도와 연구 갈래에 따라 실제 데이터 점으로 배치한 타임라인 차트다. X축은 공개·배치 연도이고, Y축은 메모리 배치·가속기, dataflow·fusion·sparsity, 분석·설계공간, Transformer·LLM 메모리의 네 갈래다. 같은 연도에 적힌 연구들도 서로 다른 갈래에서 병렬로 진행됐으며, 점 사이의 위치는 직접적인 인용 계보를 뜻하지 않는다.

![2014년부터 2024년까지 NPU 메모리와 데이터 재사용의 핵심 논문을 연도와 네 연구 갈래에 배치한 타임라인 차트](assets/npu-key-paper-timeline.png)

*차트의 편집 가능한 벡터 원본: [npu-key-paper-timeline.svg](assets/npu-key-paper-timeline.svg). 대표 이정표를 학습 목적으로 분류한 것이며 논문 수·인용 수·영향력 순위가 아니다.*

#### 연도별 발전 사항과 핵심 논문

아래 표는 이 문서의 주제인 **메모리 계층과 데이터 재사용**을 이해하는 데 필요한 대표 이정표만 고른 것이며, 전체 NPU 연구사를 빠짐없이 나열한 목록은 아니다.

| 연도 | 발전 사항 | 대표 논문·시스템 | 읽을 때 잡을 핵심 질문 |
|---|---|---|---|
| 2014 | tensor 종류별 전용 buffer와 tiling, 여러 node의 eDRAM을 이용한 model residency가 구체화됨 | [DianNao](https://users.cs.duke.edu/~lkw34/papers/diannao-asplos2014.pdf), [DaDianNao](https://people.cs.pitt.edu/~znati/Courses/cs2001/05-Student%20Presentations/FY18-Presentation/Group%204/p609-chen.pdf) | input·weight·psum 중 무엇을 어느 메모리에 두는가? |
| 2015 | sensor 가까이에서 vision을 처리하는 방식과 datacenter용 systolic inference가 병렬로 등장함 | [ShiDianNao](https://www.epfl.ch/labs/lap/wp-content/uploads/2018/05/DuJun15_ShiDianNaoShiftingVisionProcessingCloserToTheSensor_ISCA15.pdf), TPU v1 배치 시작([논문은 2017년 공개](https://arxiv.org/abs/1704.04760)) | 데이터 이동 거리를 줄일 것인가, 큰 MAC array로 처리량을 높일 것인가? |
| 2016 | 한 layer 내부 dataflow뿐 아니라 layer fusion·sparsity·PIM으로 최적화 갈래가 넓어짐 | [Eyeriss](https://eems.mit.edu/wp-content/uploads/2016/04/eyeriss_isca_2016.pdf), [Fused-Layer](https://compas.cs.stonybrook.edu/~mferdman/downloads.php/MICRO16_Fused_Layer_CNN_Accelerators.pdf), [EIE](https://arxiv.org/abs/1602.01528), [PRIME](https://cseweb.ucsd.edu/~jzhao/files/PRIME_isca2016.pdf) | 재사용·fusion·zero-skip·near-memory 중 어떤 이동을 줄이는가? |
| 2017 | 여러 accelerator를 비교하는 taxonomy가 정리되고, 실서비스 TPU와 sparse accelerator가 공개됨 | [Sze 서베이](https://arxiv.org/abs/1703.09039), [TPU v1](https://arxiv.org/abs/1704.04760), [SCNN](https://arxiv.org/abs/1708.04485), [TETRIS](https://dl.acm.org/doi/10.1145/3037697.3037702) | 동일한 workload·정밀도·메모리 경계에서 비교했는가? |
| 2018~2019 | 개별 accelerator 제안에서 나아가 dataflow 비용 모델과 mapping 설계공간 탐색이 체계화됨 | [MAESTRO](https://arxiv.org/abs/1805.02566)(2018 arXiv·2019 MICRO), [Timeloop](https://accelergy.mit.edu/timeloop.pdf)(2019 ISPASS), [Eyeriss v2](https://arxiv.org/abs/1807.07928)(2018 arXiv·2019 JETCAS) | workload·architecture·mapping을 어떻게 분리하고 비용을 계산하는가? |
| 2022 | Transformer attention을 연산량만이 아니라 HBM↔SRAM I/O 관점에서 최적화함 | [FlashAttention](https://arxiv.org/abs/2205.14135) | attention 중간 행렬을 HBM에 쓰지 않도록 어떻게 tile하는가? |
| 2023 | LLM serving에서 동적으로 커지는 KV cache의 fragmentation·중복 문제를 paging으로 다룸 | [PagedAttention/vLLM](https://arxiv.org/abs/2309.06180) | KV를 얼마나 담는 capacity 문제와 step마다 읽는 traffic 문제를 구분했는가? |
| 2024 | 여러 layer를 합칠 때 retention·recompute·reload와 buffer capacity의 trade-off를 함께 탐색함 | [LoopTree](https://arxiv.org/abs/2409.13625) | intermediate를 보존·재계산·재로드하는 선택이 traffic과 용량을 어떻게 바꾸는가? |

#### 먼저 읽을 다섯 편의 개념 역할

| 논문 | 먼저 답하려는 질문 | 핵심 기여 | 읽을 때의 주의점 |
|---|---|---|---|
| [Eyeriss, ISCA 2016](https://eems.mit.edu/wp-content/uploads/2016/04/eyeriss_isca_2016.pdf) / [JSSC 2017](https://doi.org/10.1109/JSSC.2016.2616357) | 제한된 RF·global buffer·PE array에서 CNN 이동을 어떻게 줄일까? | 1D convolution primitive 기반 RS, 동일 자원 조건의 dataflow 비교, 168-PE 칩 구현 | 200×는 1장 [계층별 접근 에너지 모델](#계층별-접근-에너지-모델)의 조건부 예시값이다 |
| [Sze et al., Proc. IEEE 2017](https://arxiv.org/abs/1703.09039) | 다양한 DNN 효율화 기법을 어떤 공통 언어로 비교할까? | WS/OS/NLR/RS data-handling taxonomy, reuse와 평가 지표 집대성 | survey의 분류는 유용한 입문 틀이지 가능한 dataflow의 완전 목록이 아님 |
| [TPU v1, ISCA 2017](https://arxiv.org/abs/1704.04760) | production inference와 tail latency 제약에서 어떤 DSA가 유리한가? | 65,536-MAC systolic matrix unit, software-managed 28MiB on-chip memory, 배치된 workload 분석 | Eyeriss/Sze의 "후속"이 아니라 독립 설계점; weight-memory와 activation 경계를 구분해야 함 |
| [MAESTRO, MICRO 2019](https://arxiv.org/abs/1805.02566) | dataflow를 간결하게 적고 성능·에너지·buffer 비용을 빠르게 추정할 수 있을까? | TemporalMap·SpatialMap·Cluster 지시어와 분석 모델, 480M DSE 사례 | 평균 3.9% absolute runtime error는 특정 MAERI RTL/Eyeriss 비교 조건의 결과; 일반 정확도 보장이 아님 |
| [Timeloop, ISPASS 2019](https://accelergy.mit.edu/timeloop.pdf) | workload·hierarchy·mapping을 분리해 넓은 mapspace를 비교할 수 있을까? | 계층형 architecture/mapping 표현, mapper, point-set/delta access model | 큰 mapspace는 heuristic sampling을 사용하므로 모든 후보를 항상 완전 탐색하는 것이 아님 |

#### 논문 관계 지도(점선=비인과, 계보 아님)

```mermaid
flowchart LR
    E["Eyeriss(2016~2017)"] -.->|"개념 비교(계보 아님)"| S["Sze 서베이(2017)"]
    S -.->|"개념 비교(계보 아님)"| T["TPU v1(2017 공개·2015 배치)"]
    T -.->|"개념 비교(계보 아님)"| M["MAESTRO(2019)"]
    M -.->|"개념 비교(계보 아님)"| L["Timeloop(2019)"]
```

#### MAESTRO와 Timeloop을 혼동하지 않기

- **MAESTRO**: data-centric directive에서 reuse·occupancy·traffic을 분석한다. 원문은 평균 3.9% absolute runtime error와 매우 빠른 분석 시간을 보고한다. 같은 비교에 등장하는 `7.2~28.8h`와 `1,029~4,116×`는 서로 정합적이다 — 두 값 모두 MAESTRO 실행 시간을 약 25초로 나타낸다: `25,920s/1,029≈25.2s`, `103,680s/4,116≈25.2s`. 반면 같은 문장의 `10ms`는 이 관계와 맞지 않는다. 개별 mapping 평가 시간과 전체 design-space-exploration 시간이 섞였을 가능성이 있다. 따라서 이 가이드는 `10ms`를 포함한 세 수치로 만든 speedup 배수를 확정 사실로 사용하지 않는다.
- **Timeloop**: workload loop nest, hardware hierarchy, mapping constraints로 mapspace를 만든 뒤 작은 공간은 exhaustive search, 큰 공간은 heuristic sampling으로 후보를 평가한다. VGG `conv3_2`의 480k mappings가 peak performance의 5% 이내이면서 energy efficiency는 약 19× 범위로 달라질 수 있음을 보였다. 여기서 **delta**(`delta_i=required_points(i+1)-required_points(i)`)는 tile 크기 차이가 아니라 연속 iteration이 요구하는 point set의 차집합이며, temporal loop의 빈 delta는 stationarity를, spatial 겹침은 multicast 가능성을 뜻한다.

#### 추천 읽기 순서

1. **Eyeriss**: 실제 loop/data movement 문제를 본다.
2. **Sze 서베이**: 사례를 taxonomy와 평가 기준으로 정리한다.
3. **TPU v1**: 같은 문제에 대한 독립적인 산업 설계점을 대조한다.
4. **MAESTRO**: mapping을 지시어와 분석 모델로 수치화한다.
5. **Timeloop**: hierarchy·mapping·search space를 일반화한다. 이 순서는 교육 순서이며 인용 계보가 아니다.

#### 체크포인트

1. TPU v1과 Sze 서베이가 같은 해(2017)에 공개됐다고 해서 TPU가 Sze 서베이의 후속이라고 말할 수 없는 이유는?

<details><summary>정답</summary>

근거: TPU는 2015년부터 datacenter에 이미 배치돼 있었고 논문 공개만 2017년으로 늦었다. 반례: 연대가 겹치는 두 문헌이라도 실제로는 독립적으로 개발된 산업 설계점일 수 있으므로, 공개 연도만으로 후속·파생 관계를 단정하면 안 된다.

</details>

2. MAESTRO와 Timeloop은 둘 다 mapping을 다루지만 표현 방식이 어떻게 다른가?

<details><summary>정답</summary>

구분 축: MAESTRO는 data-centric directive(TemporalMap/SpatialMap/Cluster)로 reuse·traffic을 **분석 모델**로 빠르게 추정하는 쪽이고, Timeloop은 workload·hierarchy·mapping을 분리해 표현한 뒤 mapspace를 exhaustive 또는 heuristic **탐색**으로 평가하는 쪽이다.

</details>

---

### 5. 온칩 buffering의 초기 대표 사례 — DianNao 계열

- **장점 키워드:** `데이터별 buffer 분리` · `tiling 재사용` · `off-chip traffic 감소`
- **단점·한계 키워드:** `온칩 용량 제약` · `고정 기능·구성` · `모델 적합성 의존`

#### 왜 필요한가

2014년 전후의 DianNao 계열은 NPU 전용 buffer와 tiling을 체계적으로 보여준 **초기 대표 사례**다. 더 이른 신경망 가속 연구도 있으므로 "최초"라고 단정하지 않는다. 이 계열의 학습 가치는 input·output/psum·weight의 접근 패턴이 서로 다르다는 점을 하드웨어 buffer 구성에 직접 반영했다는 데 있다.

#### 세대별 정리

| 세대(연도) | 논문 | 발표처 | 온칩 메모리 전략 | 재사용 메커니즘 | 학습 비중 | 근거 상태 |
|---|---|---|---|---|:--:|:--:|
| 1세대 | [DianNao](https://users.cs.duke.edu/~lkw34/papers/diannao-asplos2014.pdf) | ASPLOS 2014 | NBin(입력)/NBout(출력·psum)/SB(가중치) 3분리 스크래치패드 | 루프 tiling(Tii/Tnn 등)으로 입력뉴런·psum 재사용 극대화 | 상 | 원문 본문 확인 |
| 2세대 | [DaDianNao](https://people.cs.pitt.edu/~znati/Courses/cs2001/05-Student%20Presentations/FY18-Presentation/Group%204/p609-chen.pdf) | MICRO 2014 | 여러 node의 합산 eDRAM에 synapse를 분산 | 모델이 합산 용량에 맞을 때 off-chip DDR synapse fetch를 회피 | 상 | 원문 본문 확인 |
| 3세대(엣지) | [ShiDianNao](https://www.epfl.ch/labs/lap/wp-content/uploads/2018/05/DuJun15_ShiDianNaoShiftingVisionProcessingCloserToTheSensor_ISCA15.pdf) | ISCA 2015 | 소형 CNN 가중치 전체를 SRAM에 매핑 | PE 인접 전파(공간적 재사용) + 센서 근접 배치로 input 이동 감소 | 상 | 원문 본문 확인 |
| 확장(ISA) | [Cambricon (ISA)](https://reconfigdeeplearning.wordpress.com/wp-content/uploads/2017/02/2016-isca_cambricon-an-instruction-set-architecture-for-neural-networks_cyj.pdf) | ISCA 2016 | scratchpad와 data-transfer instruction을 ISA에 노출 | prototype은 4-bank scratchpad와 DMA-port crossbar를 사용하지만 ISA가 bank 수를 고정하지 않음 | 중 | 원문 본문 확인 |
| 확장(범용ML) | [PuDianNao](https://dl.acm.org/doi/10.1145/2694344.2694358) | ASPLOS 2015 | 여러 ML 기법을 수용하는 전용 가속기 | 7종 ML 기법의 연산 primitive와 locality 특성을 함께 분석 | 중 | 서지·초록 확인 |
| 총정리 | [DianNao Family (서베이)](https://dl.acm.org/doi/10.1145/2996864) | CACM 2016 | Buffer 분리·eDRAM·SRAM mapping의 계열 비교 | 계열 내부 재사용 전략 비교 | 중 | 서지·초록 확인 |

> 근거 상태는 URL 접근 성공이 아니라 이번 개정에서 주장에 해당하는 원문 본문을 확인했는지 표시하며('서지·초록 확인' 행은 원문 정독 전 재검증 필요), 학습 비중 '상'은 데이터별 buffer 분리·전체 mapping을 직접 다루는 사례를, '중'은 ISA·범용 ML·survey 확장 사례를 가리킨다. Cambricon prototype의 DMA-port crossbar는 PRIME의 ReRAM analog compute crossbar와 다른 구조다.

#### 설계축 매트릭스

세대별 표가 "무엇을 했는가"를 보여준다면, 아래 매트릭스는 "어떤 축에서 서로 다른 선택을 했는가"를 보여준다. 네 축은 서로 독립이라, 한 사례를 다른 사례와 비교할 때 어느 축이 갈리는지 짚을 수 있다.

| 사례 | (1) 무엇을 저장하는가 | (2) SRAM인가 eDRAM인가 | (3) single-node인가 multi-node인가 | (4) 제어가 HW 고정인가 ISA/compiler인가 |
|---|---|---|---|---|
| DianNao | 입력뉴런(NBin)·출력/psum(NBout)·가중치(SB) 3분리 | SRAM 스크래치패드 | single-node(단일 칩) | HW 고정(tiling 크기만 SW 파라미터) |
| DaDianNao | synapse(가중치) 중심 | eDRAM | multi-node 메시로 분산 | HW 고정 |
| ShiDianNao | 평가 대상 CNN weight 전체 | SRAM | single-node(센서 근접 배치) | HW 고정 |
| Cambricon(ISA) | data-transfer 대상을 데이터 종류 불문하고 ISA로 노출 | SRAM(prototype은 4-bank) | single-node | ISA/compiler가 배치·이동을 관리 |
| PuDianNao | 7종 ML 기법의 공통 연산 primitive(세부 buffer 배치는 원문 미확인) | 원문 본문 미확인 | 원문 본문 미확인 | 원문 본문 미확인 |

#### 왜 이렇게 설계되었는가

- **DianNao — 데이터 종류별 Buffer 분리 + tiling**: 입력뉴런(NBin)·출력/psum(NBout)·가중치(SB)는 접근 빈도와 재사용 패턴이 서로 다르다. 하나의 통합 스크래치패드 대신 데이터 종류별로 3분리하면 각 Buffer를 독립된 폭·포트로 튜닝할 수 있다. 다만 SRAM 용량이 레이어 전체를 담지 못하므로, `Tii`/`Tnn` 같은 tile 크기 파라미터로 "얼마나 재사용한 뒤 DRAM을 다시 볼 것인가"를 소프트웨어가 결정하게 했다. 이 tile 파라미터화 방식은 후대 tiling·dataflow 연구의 원형이 됐다.
- **DaDianNao — 합산 eDRAM residency + 멀티칩 메시**: synapse를 여러 node의 eDRAM에 분산해, 모델이 그 합산 용량에 맞을 때는 off-chip DDR fetch를 피한다. 이는 모델을 어디에 **상주(residency)**시킬지에 대한 저장 전략이며, PE 내부 RF가 데이터를 반복 재사용하는 방식(예: WS/OS dataflow)과는 별개의 선택이다. eDRAM에 상주해도 PE array 안에서는 다른 dataflow를 쓸 수 있고, eDRAM 자체의 접근·refresh 비용과 node 간 이동은 그대로 남는다.
- **ShiDianNao — SRAM 전체 매핑 + 센서 근접 배치**: 평가 대상 CNN의 weight 전체를 SRAM에 두어 off-chip weight fetch 자체를 없앤다. 이 전략이 지원하는 model 크기는 SRAM 용량에 그대로 종속된다. 여기에 PE 간 인접 전달과 센서 근접 배치를 더해 input이 이동하는 물리적 거리도 함께 줄였다.
- **Cambricon — 재사용 제어를 ISA로 노출**: data transfer와 scratchpad 사용을 instruction 수준에서 제어하게 만들었다. 논문의 prototype 구현은 DMA port와 4개 bank 사이 crossbar를 쓰지만, ISA 명세 자체는 bank 수를 규정하지 않는다. 그만큼 유연성은 얻지만, 그 대가로 compiler가 데이터 placement와 이동을 직접 관리해야 한다.
- **PuDianNao — 범용 ML로 확장**: 논문 초록에서 확인되는 범위는 k-means·k-NN·naive Bayes·SVM·선형회귀·분류트리·DNN, 총 7종의 ML 기법을 지원하고 이들의 서로 다른 computational primitive와 locality 특성을 함께 분석했다는 점이다. 세부 Buffer 조직과 데이터 배치 방식은 이번 개정에서 원문 본문을 확인하지 않았으므로 여기서는 단정하지 않는다.
- **DianNao Family 서베이**: 계열 내부의 buffer 분리, eDRAM/SRAM residency, ISA·범용 ML 확장을 비교하는 보조 자료다. 서로 다른 발표를 단일 선형 진화로 읽지 않는다.

이 사례들은 하나의 선형 진화가 아니다. 발표 연도와 설계 축을 섞은 화살표 대신, 위 매트릭스의 네 열(저장 tensor·SRAM/eDRAM·node 수·제어 방식)로 비교한다.

#### 체크포인트

1. 설계축 매트릭스의 네 축을 이용해 DaDianNao와 ShiDianNao의 온칩 메모리 전략이 어떻게 갈리는지 설명하라.

<details><summary>정답</summary>

구분 축: DaDianNao는 synapse를 여러 node의 **eDRAM**에 분산하는 **multi-node** 전략이고, ShiDianNao는 평가 대상 CNN weight 전체를 단일 **SRAM**에 담는 **single-node** 전략이다. 저장 매체(eDRAM vs SRAM)와 node 수(multi vs single) 두 축에서 갈리며, 나머지 두 축(저장 tensor=둘 다 weight 중심, 제어=둘 다 HW 고정)은 같다.

</details>

2. "DaDianNao가 eDRAM에 synapse를 상주시킨다"는 사실만으로 "DaDianNao가 특정 PE-level dataflow(WS 등)를 쓴다"고 단정할 수 없는 이유는?

<details><summary>정답</summary>

반례: eDRAM residency는 데이터를 **어디에 저장**할지를 정하는 축이고, PE-level dataflow는 그 데이터를 배열 안에서 **어떻게 반복 재사용**할지를 정하는 별개의 축이다. synapse가 eDRAM에 상주해도 PE array 내부에서는 여러 dataflow 중 하나를 고를 수 있으므로, 저장 위치 하나만으로 dataflow 종류까지 결정되지는 않는다.

</details>

---

## Part III. CNN 가속 심화 기법

### 6. PIM(Processing-in-Memory) — 장거리 operand 이동 줄이기

- **장점 키워드:** `host-facing traffic 감소` · `weight residency` · `bank 내부 병렬성 활용`
- **단점·한계 키워드:** `지원 연산 제약` · `변환·reduction 비용` · `동기화·coherence 복잡도`

이 절에서는 **Processing Near Memory(PNM, 메모리 근처 연산)**, digital PIM, analog PIM을 연산기가 놓인 위치에 따라 구분하는 방법부터 배운다.

> **이 절의 자료 범위:** 입문 흐름과 아래 다섯 도판은 Song 전자공학의 [「PIM (Processing In Memory) & PIM의 분류(PNM / Digital PIM / Analog PIM)」](https://blog.naver.com/songsite123/223496788503)(2024-07-01)을 바탕으로 학습용으로 다시 구성했다. 블로그 문장을 옮긴 축자본은 아니며, 위치 분류와 정량 주장은 [Newton, MICRO 2020](https://microarch.org/micro53/papers/738300a372.pdf) 등 연결된 원자료와 대조했다.

#### 그림으로 먼저 이해하기 — PIM은 무엇을 줄이는가

기존 구조에서는 큰 weight가 DRAM에 있고 MAC 연산기는 CPU·GPU·NPU 쪽에 있다. 필요한 weight를 외부 memory channel로 가져와 계산한 뒤 결과를 다시 memory 쪽으로 보내므로, 연산보다 데이터 이동이 병목이 될 수 있다. 특히 batch가 작아 같은 weight를 온칩에서 충분히 재사용하지 못하는 matrix-vector 연산은 이 문제에 민감하다.

PIM은 연산 기능을 memory 안쪽 또는 바로 가까이에 둔다. weight를 memory에 둔 채 가까운 연산기가 사용하면, 큰 weight가 chip I/O 경계를 반복해서 건너는 일을 줄일 수 있다.

![기존 폰 노이만 구조에서는 weight를 memory와 processing unit 사이에서 반복 이동하지만 PIM에서는 weight를 memory 쪽에 유지하는 비교 그림](assets/naver-pim-223496788503/pim-data-movement.png)

*그림: Song 전자공학의 [PIM 분류 글](https://blog.naver.com/songsite123/223496788503)이 [SK hynix·DGIST PIM 기고](https://news.skhynix.co.kr/post/dgist-series-1)를 바탕으로 제시한 비교 도판, 2026-08-13 확인. 저작권은 원작성자에게 있다.*

그림의 핵심은 다음 세 단계다.

1. **기존 구조:** memory에서 weight를 읽어 외부 연산기로 보낸다.
2. **PIM 구조:** weight는 memory 쪽에 남고 input만 가까운 연산기로 공급한다.
3. **결과:** 큰 weight의 외부 이동은 줄지만 input 배포와 최종 result 반환은 남는다.

따라서 PIM을 **모든 데이터 이동을 없애는 기술**이라고 이해하면 안 된다. 정확한 표현은 **연산 위치를 memory 쪽으로 옮겨 선택한 경계의 장거리 이동을 줄이는 기술**이다.

#### 먼저 bank 내부 길을 읽자

DRAM은 하나의 거대한 저장소가 아니라 여러 **bank(비교적 독립적으로 접근할 수 있는 메모리 구역)**로 나뉜다. 한 bank에서 데이터가 외부 연산기로 나가는 경로를 단순화하면 다음과 같다.

```text
memory cell array
  → bitline / sense amplifier (row buffer)
  → bank의 column mux / column path
  → bank 밖의 shared global bus
  → external interface
  → CPU·GPU·NPU
```

- **Memory cell array:** bit를 저장한 cell들의 배열이다.
- **Bitline:** 선택된 cell의 아주 작은 전기 신호를 전달하는 선이다.
- **Sense amplifier(감지 증폭기, 줄여서 sense amp):** 작은 전압 차이를 감지해 안정적인 `0` 또는 `1`로 키우고, 읽는 과정에서 흐트러진 cell 값도 복원한다. 활성화된 row의 데이터를 잡아 두므로 sense amplifier 묶음을 row buffer라고도 본다.
- **Bank의 column mux·column path:** row buffer 중 실제로 내보낼 column을 고르는 bank 주변회로다.
- **Shared global bus:** 여러 bank가 선택한 데이터를 함께 사용하는 bank 바깥의 공용 경로다. bank가 동시에 준비되더라도 이 경로가 좁으면 외부 전송은 직렬화될 수 있다.
- **External interface:** memory device와 host 연산 칩 사이의 I/O 경계다.

![Memory cell array, sense amplifier, column mux, external interface를 기준으로 analog PIM, digital PIM, PNM의 위치를 표시한 그림](assets/naver-pim-223496788503/pim-placement-newton.png)

*그림: Song 전자공학의 [PIM 분류 글](https://blog.naver.com/songsite123/223496788503)이 [Newton, MICRO 2020, Figure 1](https://microarch.org/micro53/papers/738300a372.pdf)의 분류를 설명한 도판, 2026-08-13 확인. 저작권은 원작성자에게 있다.*

그림에서 왼쪽의 cell에 가까울수록 한 번에 활용할 수 있는 bank 내부 병렬성은 커질 가능성이 있지만, 아직 확실한 0/1로 정리되지 않은 신호를 다뤄야 하므로 설계와 정확도 관리가 어려워진다. 오른쪽의 host에 가까울수록 안정적인 digital data를 쓰기 쉽지만, 더 많은 공용 배선과 interface를 지나야 한다.

![Sense amplifier 앞의 작은 analog 신호가 sense amplifier 뒤에서 0 또는 1의 digital 신호로 판정되는 그림](assets/naver-pim-223496788503/sense-amplifier-boundary.png)

*그림: Song 전자공학, [PIM 분류 글](https://blog.naver.com/songsite123/223496788503)의 sense amplifier 설명 도판, 2026-08-13 확인. 저작권은 원작성자에게 있다.*

#### PNM·digital PIM·analog PIM은 무엇이 다른가

이 절은 블로그와 Newton 논문이 사용한 **DRAM 중심의 위치 분류**를 따른다. 다만 두 출처가 그리는 `bank 경계`는 정확히 같지 않다. 블로그 그림은 cell array·sense amp·column mux를 하나의 bank 상자에 넣어 digital PIM을 `bank 안`이라고 설명하지만, Newton 본문은 digital PIM을 **sense amp 직후이지만 bank 바깥**, PNM을 **shared global bus 뒤**라고 표현한다. 따라서 공통 판별축은 다음처럼 읽는 것이 안전하다.

```text
sense amp 전  → DRAM analog PIM
sense amp 직후·global bus 전 → digital PIM (bank 안/밖 표기는 출처별로 다름)
global bus 뒤의 memory 쪽 compute → PNM
```

논문마다 PIM·in-memory computing(IMC)·near-memory processing(NMP)의 범위를 다르게 부르며, SRAM·ReRAM PIM에는 이 `DRAM sense amp 전·후` 기준이 그대로 맞지 않을 수 있다.

##### 1) PNM — bank 바깥, memory 가까이에서 계산

**Processing Near Memory(PNM, 메모리 근처 연산)**는 compute가 bank 바깥과 shared global bus 뒤의 memory 가까운 별도 logic·module·die에 있는 방식이다. **Near-Memory Processing(NMP)**이라는 이름도 쓰이며, 아래 AxDIMM 논문은 NMP라는 명칭을 사용한다.

- **장점 1 — 구현과 통합이 상대적으로 쉽다:** sense amp와 global bus를 지난 안정적인 digital data를 사용하고, 기존 memory die 옆의 별도 logic·module에 연산기를 둘 수 있다. cell이나 bitline을 직접 계산 회로로 바꾸는 analog PIM보다 기존 memory 구조를 더 많이 재사용할 수 있다.
- **장점 2 — host 왕복을 줄인다:** 연산 결과만 host CPU·GPU에 보내면 되므로, 원본 데이터를 전부 외부 memory channel로 꺼내 계산하는 방식보다 장거리 traffic을 줄일 수 있다.
- **단점 1 — bank 내부 이동은 남는다:** 데이터가 cell에서 sense amp와 shared global bus를 거쳐 PNM 연산기까지 와야 한다. 따라서 cell 가까이에서 계산하는 digital·analog PIM보다 bank 내부 bandwidth를 직접 활용하는 정도가 작을 수 있다.
- **단점 2 — 연결만 하면 끝나는 기술은 아니다:** 별도 logic이나 module을 연결할 패키징·interface·명령·software가 필요하고, 그 경로의 전력과 열도 관리해야 한다.

![Host의 memory controller와 DIMM 내부 NMP processing unit 사이의 명령과 결과 경로를 보여 주는 AxDIMM 그림](assets/naver-pim-223496788503/pnm-axdimm.png)

*그림: Song 전자공학의 [PIM 분류 글](https://blog.naver.com/songsite123/223496788503)이 [AxDIMM, IEEE Micro 2022](https://doi.org/10.1109/MM.2021.3097700)을 설명한 도판, 2026-08-13 확인. 저작권은 원작성자에게 있다.*

##### 2) Digital PIM — sense amp 뒤의 0/1로 계산

**Digital PIM(디지털 PIM)**은 sense amp가 판정한 digital bit를 bank 주변의 digital logic unit에서 계산한다. 블로그 그림에서는 bank 안으로, Newton 본문에서는 bank 바깥으로 표시하므로, 이 가이드에서는 **sense amp 직후·shared global bus 전의 bank periphery(주변부)** 또는 **near-bank**라고 부른다.

- **장점 1 — bank의 병렬 bandwidth를 활용한다:** 여러 bank가 각자의 연산기를 사용하면, 데이터를 shared global bus와 좁은 외부 channel로 모두 꺼내기 전에 동시에 계산할 수 있다. 그래서 PNM보다 데이터가 이동하는 경로가 더 짧아질 수 있다.
- **장점 2 — analog PIM보다 결과가 안정적이다:** sense amp가 이미 `0` 또는 `1`로 판정한 값을 사용하므로 noise와 공정 편차에 덜 민감하고, 일반적인 digital MAC과 제어 회로를 적용하기 쉽다.
- **단점 1 — memory die의 자원을 사용한다:** 연산기와 buffer가 DRAM 주변부의 면적·전력·열 예산을 차지한다. 연산기를 많이 넣을수록 memory 집적도와 냉각 설계 사이의 trade-off가 커진다.
- **단점 2 — 모든 연산을 처리하지는 못한다:** memory 안에 넣을 수 있는 연산과 precision이 제한적이다. 지원하지 않는 연산은 host로 돌아가야 하고, 여러 bank의 partial sum을 모으는 reduction과 명령·동기화 비용도 남는다.

![Samsung HBM-PIM과 SK hynix AiM에서 bank 또는 bank 주변에 processing unit이 배치된 그림](assets/naver-pim-223496788503/digital-pim-hbm-aim.png)

*그림: Song 전자공학의 [PIM 분류 글](https://blog.naver.com/songsite123/223496788503)이 [Samsung HBM-PIM](https://ieeexplore.ieee.org/document/9499894)과 [SK hynix AiM](https://ieeexplore.ieee.org/document/9731711)을 비교한 도판, 2026-08-13 확인. 저작권은 원작성자에게 있다.*

블로그 저자는 2024-07-01 게시 시점에 산업계에서 PIM이라고 부르는 사례가 주로 digital PIM이라고 설명한다. 이는 게시 시점의 저자 정리이며 현재 시장 전체의 점유율이나 모든 PIM 연구를 뜻하지 않는다. 당시 SK hynix 공식 발표도 GDDR6-AiM을 양산 일반화가 아닌 **개발 샘플**로 소개했다.

##### 3) Analog PIM — cell·bitline의 물리 신호로 계산

이 DRAM 중심 분류에서 **Analog PIM(아날로그 PIM)**은 sense amp가 0/1을 확정하기 전의 cell 전하와 bitline 전압 같은 analog 신호를 계산에 이용한다. 많은 cell의 물리 반응을 동시에 합쳐 matrix-vector multiplication을 수행할 수 있어 내부 병렬성 잠재력이 크다. [DynaPlasia](https://pure.kaist.ac.kr/en/publications/dynaplasia-an-edram-in-memory-computing-based-reconfigurable-spat/)는 28nm CMOS로 제작된 eDRAM 기반 in-memory computing 연구 칩의 한 사례다.

- **장점 1 — 데이터 이동 경로가 가장 짧다:** 저장된 값을 안정적인 digital bit로 바꾸고 멀리 옮기기 전에 cell·bitline에서 바로 계산하므로, 세 방식 중 data movement를 가장 많이 줄일 잠재력이 있다.
- **장점 2 — 많은 곱셈과 덧셈을 동시에 수행할 수 있다:** 여러 cell의 물리 반응과 bitline의 합산을 이용하므로 matrix-vector multiplication 같은 규칙적인 연산에서 매우 큰 병렬성과 에너지 효율을 얻을 가능성이 있다.
- **단점 1 — 정확도와 재현성 관리가 어렵다:** 아직 `0` 또는 `1`로 확정되지 않은 작은 전압·전하를 사용하므로 noise·공정 편차·온도의 영향을 받는다. 제한된 precision을 보완하려면 calibration과 오류 보정이 필요하다.
- **단점 2 — 변환 회로 비용이 크다:** 결과를 digital system이 쓰려면 **Analog-to-Digital Converter(ADC, 아날로그-디지털 변환기)**가 필요하고, 입력을 analog 신호로 만들 때는 **Digital-to-Analog Converter(DAC, 디지털-아날로그 변환기)**가 필요할 수 있다. 이 변환기의 면적·전력·지연이 cell 계산에서 얻은 이점을 줄일 수 있다.
- **단점 3 — 적용할 수 있는 연산이 제한적이다:** analog 물리 현상에 잘 맞는 matrix-vector multiplication에는 유리하지만, 복잡한 제어와 다양한 연산을 모두 처리하기 어렵다. 따라서 cell에서 계산한다는 사실만으로 전체 system이 항상 빠르거나 효율적인 것은 아니다.

ReRAM 같은 저항성 memory에서 cell의 conductance(전도도)와 전류 합을 이용하는 analog in-memory computing도 가까운 계열이지만, DRAM과 cell·읽기 회로가 다르다. 따라서 [PRIME](https://cseweb.ucsd.edu/~jzhao/files/PRIME_isca2016.pdf) 같은 ReRAM 사례에 위 DRAM sense amp 경계를 그대로 대입하지 않는다.

#### 세 방식의 차이를 한 표로 보기

| 구분 | PNM | Digital PIM | Analog PIM |
|---|---|---|---|
| compute 위치 | bank/global bus 바깥의 memory 가까운 logic | sense amp 뒤 bank 주변부 | sense amp 전의 cell array·bitline 쪽 |
| 계산에 쓰는 값 | 안정적인 digital data | sense amp가 판정한 digital bit | cell 전하·bitline 전압 같은 sense amp 전 analog 신호 |
| 대표 장점 | host 왕복 감소, 기존 memory와 통합 용이 | bank 병렬 bandwidth 활용, 안정적인 digital 연산 | 가장 짧은 이동, cell-level 대규모 병렬 연산 잠재력 |
| 대표 단점 | bank→연산기 이동, module/logic 연결 | die 면적·전력·열, 지원 연산·command·reduction 제약 | ADC/DAC, noise·variation, precision·calibration, 연산 제약 |
| 잘 맞는 선택 기준 | 기존 memory와의 호환성·구현 용이성이 중요할 때 | 이동 감소와 digital 정확도의 균형이 중요할 때 | 규칙적인 대규모 행렬 연산과 낮은 precision이 허용될 때 |
| 대표 예 | AxDIMM, 3D-stack logic tier | HBM-PIM, AiM, Newton | DynaPlasia 같은 eDRAM analog IMC 연구 |

한 줄로 정리하면, **연산기가 cell에 가까워질수록 이동 거리와 bandwidth 활용 잠재력은 커지지만, 신호 안정성과 구현 난도는 불리해지는 trade-off**다. 블로그는 같은 DRAM을 가정한 직관으로 내부 bandwidth 잠재력을 `Analog > Digital > PNM`, 신호 안정성과 구현 용이성을 반대 방향으로 설명한다. 이것은 **경향을 이해하는 출발점**이지 모든 제품의 절대 순위가 아니다. memory 종류, bank 수, bus 폭, logic 위치, precision, workload와 software stack이 달라지면 실제 system bandwidth·성능·정확도·비용 순위도 달라질 수 있다.

여기서 bandwidth는 단순히 “한 번에 꺼내는 양”이 아니라 보통 **단위 시간당 전달 가능한 데이터 양(B/s)**이다. PIM은 외부 memory channel의 물리적 폭 자체를 자동으로 넓히는 것이 아니라, bank마다 존재하는 넓은 내부 경로 가까이에서 계산해 **외부로 보내야 하는 byte를 줄이고 내부 병렬 bandwidth를 활용**한다.

#### PIM 경계 회계

먼저 결론. `M=K=1024`인 GEMV의 경계 traffic은 conventional `1,053,696 B` 대 이상적 near-bank PIM `5,120 B`로, 같은 host 경계에서 약 **206×** 작다. `y = W·x`에서 `W`는 M×K INT8, `x`는 K INT8, `y`는 M INT32이고, weight가 온칩에 없고 output psum은 최종까지 PIM 쪽에 둔다는 조건이다.

```text
conventional bytes ≥ M·K + K + 4M   (W가 host 경계를 넘음)
PIM host-boundary  ≥ K + 4M          (W는 host 경계를 안 넘음)
```

`M=K=1024`면 conventional = `1,048,576 + 1,024 + 4,096 = 1,053,696 B`, PIM host-visible 하한 = `1,024 + 4,096 = 5,120 B`, 비율 = `205.8 ≈ 206×`다.

이 숫자를 읽을 때 두 가지를 못박는다.

- **성능·에너지 배수가 아니다.** host 경계의 steady-state per-GEMV **traffic 비율**이며, x fan-out·W internal read·bank psum·reduction·converter 비용은 생략했다.
- **amortize 조건이 필요하다.** W가 PIM memory에 이미 배치된 뒤 반복 실행하며, 최초 load/update 비용은 여러 GEMV에 나눈다고 가정한다.

```mermaid
flowchart LR
    subgraph CONV["기존 경계: W가 host 경계를 넘음"]
      W1[("W: M·K bytes")] -->|"장거리 이동"| PE1["온칩 PE"]
      X1["x: K bytes"] --> PE1 -->|"y: 4M bytes"| H1["상위 계층"]
    end
    subgraph PIMB["PIM 경계: W는 경계를 안 넘음 (줄인 경계)"]
      W2[("W: bank 내부 상주")] -.->|"internal read = 새 비용"| B["near-bank compute"]
      X2["x: K bytes"] --> B -->|"reduction = 새 비용"| R["bank psum reduction"]
      R -->|"y: 4M bytes"| H2["상위 계층"]
    end
```

PIM은 `M·K`짜리 W traffic을 host 경계에서 줄이는 대신, 그 일을 bank 내부 read·reduction이라는 **새 비용**으로 옮긴다. 비교는 단계 수가 아니라 같은 boundary의 byte로 하고, 옮겨 간 내부 비용도 별도로 계산해야 한다.

#### PIM이 자동으로 없애지 못하는 이동

- input vector·activation을 여러 bank나 array에 배포하는 이동
- memory cell·bitline에서 값을 읽고 digital/analog로 변환하는 이동과 에너지
- 여러 bank가 만든 partial sum(psum)을 합치는 reduction
- 결과를 host나 다음 layer로 전달하는 이동
- 주소·명령·동기화와 cache coherence traffic

#### 대표 설계와 범위

| 위치·방식 | 대표 연구·제품 사례 | 줄이는 경로 | 새로 커지는 비용·제약 |
|---|---|---|---|
| **PNM / 3D-stack logic tier** | [AxDIMM](https://doi.org/10.1109/MM.2021.3097700), [Neurocube](https://doi.org/10.1109/ISCA.2016.41), [TETRIS](https://dl.acm.org/doi/10.1145/3037697.3037702) | host CPU/GPU와 memory module 사이 왕복 | module·TSV·vault mapping, logic/memory 공정 차이, 열·전력 |
| **Near-bank digital PIM** | [Newton](https://microarch.org/micro53/papers/738300a372.pdf), [Samsung HBM-PIM](https://semiconductor.samsung.com/news-events/news/samsung-develops-industrys-first-high-bandwidth-memory-with-ai-processing-power), [SK hynix AiM](https://news.skhynix.com/sk-hynix-develops-pim-next-generation-ai-accelerator/) | bank의 weight를 외부 compute로 보내는 traffic | 지원 연산, die 면적·전력·열, command, bank 활용률, host/PIM 동기화 |
| **DRAM/eDRAM analog IMC** | [DynaPlasia](https://pure.kaist.ac.kr/en/publications/dynaplasia-an-edram-in-memory-computing-based-reconfigurable-spat/) | cell·bitline 가까이에서 analog 연산 | ADC/DAC, leakage, noise·variation, precision, calibration |
| **비-DRAM analog IMC** | [PRIME](https://cseweb.ucsd.edu/~jzhao/files/PRIME_isca2016.pdf) | ReRAM conductance를 이용한 matrix-vector operand 이동 | ADC/DAC, noise·variation, precision, write endurance; DRAM taxonomy와 회로 경계가 다름 |
| **In-cache / SRAM compute** | [Neural Cache](https://arxiv.org/abs/1805.03718) | cache array 밖 operand 전송 | bit-serial latency, cache 기능과 자원 경합; DRAM의 sense amp taxonomy와 정확히 같지 않음 |

Samsung의 2021 HBM-PIM 발표는 기존 HBM2 대비 두 배 이상 성능과 70% 이상 energy reduction이라는 **회사 평가 결과**를 제시한 prototype 사례다. 이를 모든 PIM의 보편적 성능으로 일반화하지 않는다. [PIMfused](https://arxiv.org/abs/2511.07985)는 near-bank PIM에서도 inter-bank intermediate traffic이 남을 수 있음을 fusion과 함께 탐색한 2025 arXiv preprint이며, 한 workload의 최신 사례이지 “PIM은 fusion과 결합해야 완성된다”는 보편 명제의 증거는 아니다.

#### 언제 이득이 줄어드는가

- **재사용이 이미 큰 경우:** batch가 커 weight를 온칩에서 여러 번 쓰면 conventional의 weight byte도 amortize된다.
- **input/output이 큰 경우:** weight traffic을 줄여도 activation 배포와 result reduction이 새 병목이 된다.
- **bank 불균형:** mapping이 일부 bank에 몰리면 내부 bandwidth를 충분히 활용하지 못한다.
- **연산 범위가 좁은 경우:** 지원하지 않는 activation·normalization·control flow가 host로 돌아가 intermediate traffic을 만든다.
- **정밀도 비용이 큰 경우:** analog PIM은 ADC/DAC와 calibration이, digital PIM은 area·density·열 손실이 이득을 상쇄할 수 있다.
- **최초 배치가 잦은 경우:** W가 자주 바뀌어 PIM memory로 load하는 비용을 여러 실행에 나누지 못하면 host-facing 절감 폭이 작아진다.

#### 체크포인트

1. **(분류형)** compute가 (a) global bus 뒤 DIMM 쪽, (b) sense amp 뒤 bank 주변부, (c) sense amp 전 cell array에 있을 때 각각 무엇이라고 부르는가?
   <details><summary>정답</summary>

   이 절의 DRAM 중심 분류에서는 (a) PNM, (b) digital PIM, (c) analog PIM이다. 다른 memory 기술이나 논문에서는 용어 범위가 달라질 수 있다.
   </details>

2. **(계산형)** `y=W·x`(`W`: M×K INT8, `x`: K INT8, `y`: M INT32), `M=K=512`. conventional DRAM↔chip 최소 traffic과 이상적 near-bank PIM의 host-boundary 최소 traffic, 그리고 두 값의 비율을 구하라.
   <details><summary>정답</summary>

   conventional = `M·K+K+4M = 262,144+512+2,048 = 264,704 B`, PIM = `K+4M = 512+2,048 = 2,560 B`, 비율 = `264,704/2,560 ≈ 103×`. **단위 B, host-facing traffic 경계**이며 성능·에너지 배수가 아니다.
   </details>

3. **(경계·회계 개념형)** 이상적 near-bank PIM이 host 경계에서 W traffic을 줄였다고 하자. PIM이 자동으로 없애지 못하는 이동을 최소 두 가지 고르고 각각 어느 경계에서 남는지 말하라.
   <details><summary>정답</summary>

   (a) bank/cell **내부 read와 변환**, (b) input x의 **bank fan-out**, (c) 여러 bank의 **psum reduction**은 PIM 내부 경계에 남고, (d) y를 host로 전달하는 이동은 host-facing 경계에 남는다. W가 PIM memory에 상주해 최초 load가 amortize된 steady state여야 host-boundary W traffic이 0에 가까워진다.
   </details>

---

### 7. Fused-Layer·Cross-Layer — 중간 특징맵을 온칩에 유지

- **장점 키워드:** `중간 DRAM write/read 제거` · `producer-consumer locality` · `지연·에너지 감소`
- **단점·한계 키워드:** `SRAM live-set 증가` · `halo 중복` · `스케줄링·동기화 복잡도`

#### producer intermediate 원리

layer를 하나씩 실행하면 producer의 output activation을 DRAM에 쓴 뒤 consumer가 다시 읽는다. Fusion은 producer가 만든 **activation tile**을 SRAM/NoC에서 consumer가 바로 쓰게 해 이 중간 write+read를 없앤다. 핵심은 "레이어 경계를 항상 DRAM 경계로 만들지 않는다"이다. weight traffic과 최종 input/output traffic까지 자동으로 한 번이 되지는 않는다.

[Fused-Layer CNN Accelerators](https://compas.cs.stonybrook.edu/~mferdman/downloads.php/MICRO16_Fused_Layer_CNN_Accelerators.pdf)(MICRO 2016)는 좁은 조건에서 측정했다. 대상은 VGGNet-E의 **앞 5개 convolution layer, image 1장, feature map traffic**이다. 이 조건에서 362 KB 온칩 저장(원문 표기)으로 off-chip feature map traffic을 `77 MB → 3.6 MB`로 줄였다. 약 `77/3.6 ≈ 21.4×`, 즉 95.3% 감소다. 이 수치는 그 network·layer·feature map 경계의 결과다. 다른 network·layer나 weight traffic에는 그대로 적용하지 않는다.

```mermaid
flowchart TB
    subgraph LBL["Layer-by-layer: 중간 activation이 DRAM 경계를 넘음"]
      L1["producer"] -->|"activation write"| D[("DRAM")]
      D -->|"activation read"| L2["consumer"]
    end
    subgraph FUSED["Fused tile: 같은 activation tile이 온칩에 머묾"]
      T1["producer tile"] -->|"SRAM/NoC forwarding"| T2["consumer tile"]
    end
```

#### fusion halo 모델

fusion이 공짜가 아닌 이유가 halo다. stride 1, dilation 1인 `R×S` convolution에서 consumer output tile이 `T_h×T_w`이면, 필요한 producer 영역은 가장자리가 겹쳐 `(T_h+R-1)×(T_w+S-1)`로 커진다. channel C, element size b일 때 이 activation의 단순 용량은:

```text
required_bytes = (T_h + R - 1) × (T_w + S - 1) × C × b
```

**이 식은 stride=dilation=1의 interior tile 조건에서만 성립한다.** 일반 stride/dilation은 식이 달라지므로 조건을 생략하지 않는다. 예로 `T_h=T_w=8, R=S=3, C=64, b=2 B`면 `required_bytes = 10·10·64·2 = 12,800 B`, output tile 자체는 `8·8·64·2 = 8,192 B`이므로 halo가 `4,608 B`를 더 요구한다.

```mermaid
flowchart TD
    O["consumer 출력 tile: T_h×T_w (가장 좁음)"] -->|"R×S conv 역추적"| A["layer L 입력: (T_h+R-1)×(T_w+S-1)"]
    A -->|"다시 역추적"| B["layer L-1 입력: 더 넓어짐"]
    B -->|"누적"| C["가장 앞 layer 입력: receptive field 최대 (가장 넓음)"]
```

여러 layer를 거꾸로 추적하면 필요한 입력 영역이 layer마다 커져 위처럼 **역피라미드**(위=좁은 출력, 아래=넓은 입력)가 된다. 인접 tile이 겹치는 이 halo를 처리하는 선택은 세 가지이고, 각각 무엇을 줄이고 늘리는지가 다르다.

| 선택 | 줄이는 것 | 늘리는 것 | 유리한 상황 |
|---|---|---|---|
| **retention** (SRAM에 overlap 보존) | 재계산, 상위 계층 재로드 | SRAM 용량, activation lifetime | SRAM 여유가 있고 halo가 작을 때 |
| **recompute** (필요할 때 재계산) | SRAM 용량 | MAC 수, input read | 계산이 싸고 SRAM이 빠듯할 때 |
| **reload** (상위 계층에서 다시 읽음) | 계산, SRAM 용량 | 상위 경계 traffic | traffic 여유가 계산·용량보다 클 때 |

즉 **halo 재계산은 fusion의 필수 결과가 아니라 retention·recompute·reload 사이의 선택**이다. [LoopTree](https://arxiv.org/abs/2409.13625)는 이 선택과 tiling을 함께 탐색한다.

#### 추가 상충 관계

- [Tangram](https://mast.stanford.edu/pubs/tangram_optimized_coarse_grained_dataflow_for_scalable_nn_accelerators/)은 producer-consumer가 tile을 즉시 넘기도록 layer 순서를 교대한다. 그만큼 pipeline balance와 buffering schedule이 중요해진다.
- residual connection은 activation lifetime을 늘린다. [Shortcut Mining](https://web.engr.oregonstate.edu/~chenliz/publications/2019_HPCA_Shortcut%20Mining.pdf)의 "약 40%"는 ResNet-152 분석에서 shortcut data가 feature map access에서 차지한 조건부 비율이며 모든 ResNet의 보편값이 아니다. [ShortcutFusion](https://arxiv.org/abs/2106.08167)의 47.8~84.8% off-chip-access 감소도 해당 평가 설정의 결과다.
- fusion group·tile·retention 선택은 큰 탐색공간을 만든다. [DNNFuser](https://arxiv.org/abs/2201.11218)의 66~127× mapper speedup은 조건부 수치다. 특정 search mapper와 비슷한 mapping quality를 낸 one-shot inference 설정에서 나온 값이다. [Fast and Fusiest](https://arxiv.org/abs/2602.15166)도 2026년 현재 arXiv preprint이므로 확립된 일반 결과와 분리해 읽는다. 검증할 때는 intermediate activation bytes 절감에서 halo/recompute bytes와 extra MAC를 다시 빼야 한다.

#### 체크포인트

1. **(계산형)** stride=dilation=1, `R×S=3×3`, output tile `T_h=T_w=4`, channel `C=32`, element size `b=2 B`다. producer 영역의 `required_bytes`, output tile 자체 용량, halo 추가분을 각각 구하라.
   <details><summary>정답</summary>

   `required_bytes = (T_h+R-1)(T_w+S-1)·C·b`(stride=dilation=1 조건) = `(4+3-1)·(4+3-1)·32·2 = 6·6·32·2 = 2,304 B`. output tile 자체 = `4·4·32·2 = 1,024 B`, halo 추가분 = `2,304-1,024 = 1,280 B`. **단위 B, 경계는 producer activation(온칩 SRAM/NoC) 용량**이다.
   </details>

2. **(경계·회계 개념형)** "fusion을 하면 halo를 반드시 재계산해야 한다"가 왜 틀렸는지, 세 선택 중 하나를 반례로 들어 설명하라.
   <details><summary>정답</summary>

   halo(인접 tile 겹침)를 처리하는 방법은 **retention/recompute/reload 세 선택**이다. 반례로 **retention**은 겹침을 SRAM에 보존해 재계산도 재로드도 하지 않는다(대신 SRAM 용량·lifetime↑). 재계산은 SRAM이 빠듯해 recompute를 고를 때의 결과일 뿐이다. 조건: 어느 선택이 유리한지는 SRAM 용량·계산 비용·상위 경계 traffic 중 무엇이 병목인지에 달렸다.
   </details>

---

### 8. Sparse·Compression — 이동량과 연산량 줄이기

- **장점 키워드:** `zero-skip` · `저장·traffic 감소` · `MAC 수 감소`
- **단점·한계 키워드:** `metadata 오버헤드` · `불규칙 접근·decode` · `PE load imbalance`

#### 재사용과 희소성 구분

0이 많은 tensor(pruning된 weight, ReLU 뒤 activation)도 있지만 모든 model/tensor가 sparse하지는 않다. 핵심은 이동·연산을 줄이는 세 레버가 서로 다른 축이라는 것이다 — 압축이 tensor를 SRAM에 넣어 재사용을 키우는 것은 간접 효과일 뿐, **sparsity**(유효값 자체를 줄임)와 **reuse**(같은 값을 여러 번 씀)를 같다고 부르지는 않는다.

- **재사용(reuse)**: 같은 유효값을 여러 번 써서 이동을 줄인다.
- **avoid(zero-skip)**: 0인 operand의 저장·전송·계산을 건너뛴다.
- **compress**: nonzero 값과 위치 metadata만 옮겨 저장·전송량을 줄인다.

#### metadata까지 포함한 break-even

작은 예로 감을 잡자. 3×3 INT16 matrix `[5,0,0; 3,0,7; 0,0,2]`는 dense로 `9×2 = 18 B`다. nnz=4인 CSC가 INT16 value, uint8 row index, uint8 column pointer를 쓴다고 단순화하면:

```text
values          = 4 × 2B = 8B
row indices     = 4 × 1B = 4B
column pointers = (3+1) × 1B = 4B
합계            = 16B
```

이 작은 예에서는 겨우 2 B만 줄어든다. index/pointer가 16-bit면 `8+8+8 = 24 B`로 dense보다 오히려 커진다. **여기서 산정한 값은 index/pointer metadata까지 포함한 payload 크기뿐이며, alignment·base pointer·dimension metadata는 이 단순 예에서 제외했다.** 실제 CSC는 그런 항목이 더 붙는다. 그래서 16 B/24 B를 실제 저장 할당량으로 오해하면 안 된다. "0이 있다"만으로 traffic 감소를 결론 내리면 안 된다. metadata·alignment·decode 비용을 함께 반영해야 한다. 일반 압축 이득 조건은:
```text
nnz × (value_bytes + index_bytes) + pointer/header_bytes
    < dense_elements × value_bytes
```

#### 하드웨어가 해야 하는 일

sparse를 실제 이득으로 바꾸려면 하드웨어가 아래 네 단계를 처리해야 하고, 각 단계가 새 비용(mermaid 엣지)을 만든다.

```mermaid
flowchart LR
    Z["zero-skip: 0 operand의 MAC 생략"] -->|"detect·bubble overhead"| C["compressed storage: nonzero+metadata만 이동"]
    C -->|"encode/decode·random access 비용"| M["matching/scatter-accumulate: 좌표 정렬·누산"]
    M -->|"좌표 매칭 비용"| L["load balance: PE별 nnz 균형"]
    L -->|"imbalance 잔여 비용"| OUT["유효 절감"]
```

- **zero-skip**: 0 operand의 MAC를 생략한다. detect/control overhead와 bubble을 숨겨야 한다.
- **compressed storage**: nonzero value와 위치 metadata만 옮긴다. encoding/decoding과 random access 비용이 생긴다.
- **matching/scatter-accumulate**: 곱해질 weight/activation 좌표를 맞추고 결과를 올바른 output에 누산한다.
- **load balance**: PE마다 nnz 수가 다르면 가장 늦은 PE가 전체 시간을 결정하므로 work queue나 structured sparsity가 필요하다.

[SCNN](https://arxiv.org/abs/1708.04485)의 PT-IS-CP는 planar tile을 PE에 배치하고 input을 stationary하게 유지하며, 호환되는 compressed weight/activation group으로 Cartesian products를 만든 뒤 encoded coordinate로 scatter-accumulate한다(전역 broadcast가 아니다). [Cambricon-X](https://doi.org/10.1109/MICRO.2016.7783723)는 **nonzero weight의 index로 필요한 input neuron을 선택**하는 weight-sparsity 설계로, activation nonzero를 검출하는 Cnvlutin과 구분해야 한다.

#### 대표 결과를 baseline과 함께 읽기

아래 배수는 **각 논문의 공정·workload·baseline이 서로 달라** 교차 순위로 쓰면 안 된다. 반드시 baseline과 한 묶음으로 읽는다.

| 연구 | 메커니즘 | 원문 결과의 범위(baseline 포함) |
|---|---|---|
| SCNN, ISCA 2017 | compressed weight+activation, Cartesian-product PE | comparable dense accelerator 대비 평균 2.7× performance, 2.3× energy reduction |
| [EIE](https://arxiv.org/abs/1602.01528), ISCA 2016 | compressed FC model을 SRAM에 두고 CSC/zero-skip | batch-1 FC workload에서 CPU/GPU 대비 189×/13× speedup, 24,000×/3,400× energy efficiency. 별도로 언급되는 "약 120×"는 45nm에서 32-bit DRAM 접근(640 pJ) 대 SRAM 접근(5 pJ)의 **component access** 비교로, 계산상 `640/5 = 128×`를 느슨하게 근사한 값이다(약 6% 차). engine speedup이 아니다 |
| Cnvlutin, ISCA 2016 | runtime zero activation skip | activation sparsity와 aligned access format의 공동 설계 |
| Cambricon-X, MICRO 2016 | compressed weight index로 필요한 input 선택 | 논문의 DaDianNao 계열 baseline 대비 평균 7.23× speedup, 6.43× energy saving |
| Cambricon-S, MICRO 2018 | coarse-grained pruning + local quantization | metadata·irregularity를 낮추는 대신 pruning granularity 제약 |
| [Eyeriss v2](https://arxiv.org/abs/1807.07928), JETCAS 2019 | hierarchical mesh와 compressed-domain processing | batch-1 sparse MobileNet에서 original Eyeriss 대비 12.6× throughput, 2.5× energy efficiency |

Fine-grained sparsity는 잠재 압축률이 높지만 metadata·irregular access·scatter conflict·PE imbalance가 크다. Structured sparsity는 하드웨어가 다루기 쉽지만 허용 zero pattern이 제한된다. 최종 판단은 `줄인 value bytes + 줄인 MAC`과 `metadata + decode + imbalance`를 같은 workload/baseline에서 비교해야 한다.

#### 체크포인트

1. **(계산형)** 4×4 INT16 matrix에 nonzero가 5개(nnz=5)다. dense 저장량과, INT16 value·uint8 row index·uint8 column pointer를 쓰는 CSC 저장량을 구하라. index/pointer가 16-bit면 어떻게 되는지도 구하라(alignment는 이 단순 payload 예에서 제외).
   <details><summary>정답</summary>

   dense = `16 × 2 B = 32 B`. **uint8 CSC** = values `5×2` + row `5×1` + colptr `(4+1)×1` = `10+5+5 = 20 B` → `−12 B`(37.5%). **uint16 index/pointer CSC** = `10+10+10 = 30 B` → `−2 B`(6.25%, index 폭이 커지면 이득이 거의 사라진다). **단위 B, 저장 payload 경계**이며 index/pointer metadata는 포함하되 alignment는 제외했다.
   </details>

2. **(경계·회계 개념형)** "압축으로 tensor가 작아지면 그게 곧 재사용을 늘린 것"이 왜 부정확한지, 재사용과 희소성이 다른 축임을 들어 설명하라.
   <details><summary>정답</summary>

   재사용과 희소성은 [재사용과 희소성 구분](#재사용과-희소성-구분)의 다른 레버다. **재사용**은 같은 유효값을 여러 번 써 이동을 줄이고, **희소성**은 유효값 자체(nonzero)를 줄인다. 압축이 tensor를 SRAM에 넣어 재사용 기회를 키우는 것은 **간접 효과**이지 압축=재사용이 아니다. 조건: 이 효과는 tensor가 온칩 경계 안에 상주하고 metadata·decode 비용이 이득을 상쇄하지 않을 때만 성립한다.
   </details>

---

## Part IV. 현대 워크로드

> CNN에서 익힌 tiling·reuse·경계 회계를 Transformer/LLM의 prefill·decode와 KV cache로 옮긴다.

### 9. Transformer/LLM — prefill·decode·attention·KV cache

- **장점 키워드:** `prefill 병렬성` · `batch weight 재사용` · `attention I/O 절감` · `paged KV 관리`
- **단점·한계 키워드:** `decode 대역폭 병목` · `KV capacity·traffic 증가` · `batch/latency 상충` · `분산 통신 비용`

#### 범위: inference의 두 phase를 먼저 나눈다

프롬프트 512개 token을 한 번에 처리하는 것(prefill)과 그 뒤 token을 하나씩 생성하는 것(decode)은 같은 모델이라도 메모리 병목이 다르다. 앞 장의 CNN 원리는 그대로 쓰이지만, autoregressive inference를 하나의 평균으로 뭉뚱그리면 병목을 놓친다.

| Phase | 한 번에 처리하는 token row | 대표 연산 모양 | 흔한 메모리 문제 |
|---|---:|---|---|
| Prefill | prompt의 여러 token을 병렬 처리 | 큰 GEMM, 전체 attention | attention 중간값·activation I/O, SRAM tile 크기 |
| Decode | sequence마다 새 token 1개(batching으로 request 결합) | 작은-M GEMM/GEMV, 기존 KV와 attention | weight streaming, 길어지는 KV read, batch/latency 상충 |

[Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102)는 낮은 batch generation과 큰 batch input processing의 활용률이 다르며 context·partitioning·latency를 함께 최적화해야 함을 TPU v4 기반으로 보인다.

#### batch가 weight 재사용과 OI를 바꾼다

linear layer `Y=XW`에서 `X`는 B×K, `W`는 K×N이다. weight precision이 `s_w` byte이고, activation/output traffic을 잠시 제외하면(`1 MAC=2 ops`, 학습 계약):

```text
ops = 2BKN
weight bytes = s_w·KN
weight-only OI 상한 = 2B / s_w  [ops/B]
```

INT8 weight(`s_w=1`)면 decode의 B=1 row는 weight-only OI 상한이 약 2 ops/B다. B=64 row를 묶으면 약 128 ops/B다. OI가 상한이지 예측이 아니라는 점은 3장 [Roofline 상한 해석](#roofline-상한-해석) 참조. 실제 OI는 분모에 X·Y·KV traffic을 더하면 더 낮다. Prefill은 token을 큰 GEMM으로 묶기 쉽다. 반면 latency가 중요한 decode는 B가 작아 weight bandwidth에 민감하다. Continuous batching은 B와 weight reuse를 높인다. 다만 request별 scheduling latency와 KV capacity를 함께 소비한다.

#### Attention I/O — S×S를 외부 메모리에 만들지 않기

sequence length가 S=4096이면 한 head의 score matrix `QKᵀ`만 S×S≈16.8M 원소다. 순진하게 구현하면 이 중간값이 kernel 사이에 HBM/DRAM으로 materialize된다. [FlashAttention](https://arxiv.org/abs/2205.14135)은 Q/K/V를 SRAM 크기에 tile하고 online softmax로 exact attention을 계산한다.
그 결과 HBM↔SRAM read/write를 줄인다. attention을 근사한 것이 아니라 loop order·tiling·fusion을 바꾼 것이다. [FLAT](https://arxiv.org/abs/2107.06419)은 accelerator dataflow에서 attention을 fusion·tiling해 같은 quadratic intermediate footprint를 피한다.
중간 특징맵(producer 출력)을 DRAM에 쓰지 않고 온칩에 유지하는 원리는 7장 [producer intermediate 원리](#producer-intermediate-원리) 참조. 두 연구는 이 원리를 attention에 적용한 것이다. 구현 수준만 GPU kernel과 accelerator dataflow로 다르다.

#### KV cache — capacity와 매 token read를 분리한다

dense attention의 KV cache 용량은 다음 식으로 계산한다.

```text
KV bytes = 2 × L × B × T × H_kv × D_head × s
2=key+value;  L=layer 수, B=batch/request 수, T=cached context 길이
H_kv=KV head 수, D_head=head dimension, s=element bytes
```

`L=32, B=1, T=4096, H_kv=8, D_head=128, BF16(s=2)`이면:

```text
KV capacity = 2×32×1×4096×8×128×2 = 536,870,912 B = 512 MiB
새 token append = 512 MiB / 4096 = 128 KiB
```

full dense decode는 새 token마다 기존 context의 K/V를 다시 참조한다. 이 예에서 **모든 기존 K/V를 한 번씩 읽는다고 가정하여 계산한 layer 합산 논리적 참조량은 약 512 MiB**이고, 매 step 새 K/V 128 KiB가 append된다. 이는 논리적 참조량이지 물리 HBM read의 고정값이나 최댓값이 아니다 — 실제 physical traffic은 tile/cache residency, kernel fusion, partitioning에 따라 달라진다.

```mermaid
flowchart TD
  P["prefill: prompt 전체를<br/>full attention으로 처리"] --> C[("KV cache 생성<br/>2·L·B·T·H_kv·D_head·s")]
  C --> A["decode step: 새 token K/V append<br/>step당 +128 KiB"]
  A --> R["기존 KV를 논리적으로 참조<br/>layer 합산 ≈512 MiB"]
  R --> N["다음 token → T 증가<br/>KV가 선형으로 성장"]
  N --> A
```

- **MHA**: 보통 query head 수만큼 KV head를 둔다.
- [**MQA**](https://arxiv.org/abs/1911.02150): KV head 하나를 공유해 incremental decode의 KV capacity/bandwidth를 크게 줄인다.
- [**GQA**](https://arxiv.org/abs/2305.13245): query head를 여러 KV group에 나눠 MHA와 MQA 사이 quality/속도 지점을 만든다.

즉 KV 최적화는 "같은 K/V를 더 재사용"하는 것만이 아니라 `H_kv`·precision·T·B 자체를 줄이거나 계층에 배치하는 문제다.

#### PagedAttention은 무엇을 해결하고 무엇을 해결하지 않는가

[PagedAttention/vLLM](https://arxiv.org/abs/2309.06180)은 request마다 길이가 다르고 KV cache가 동적으로 자라는 serving에서 KV를 fixed-size block으로 관리한다. fragmentation과 redundant duplication을 줄이고 block 공유를 가능하게 해 더 큰 batch를 수용한다.

이는 주로 **capacity allocation과 sharing**의 해법이다. 각 decode step이 attention을 위해 읽는 K/V 원소의 논리적 양을 자동으로 없애지는 않는다. 따라서 세 축을 구분한다.

| 문제 | 대표 해법 | 직접 줄이는 것 |
|---|---|---|
| attention intermediate I/O | FlashAttention, FLAT | HBM/DRAM materialization과 tile read/write |
| KV tensor 자체의 크기 | MQA/GQA, lower precision | `H_kv` 또는 bytes/element |
| KV allocation 낭비 | PagedAttention | fragmentation·duplication, batch capacity |

#### 단일 NPU 밖의 계층

모델·KV가 한 device에 들어가지 않으면 메모리 계층은 accelerator 간 interconnect까지 확장된다. Tensor parallelism은 matrix를 나누지만 collective communication을 만든다([Megatron-LM](https://arxiv.org/abs/1909.08053)). MoE는 token마다 일부 expert만 계산해 arithmetic을 sparse하게 만든다([Switch Transformer](https://arxiv.org/abs/2101.03961)). 대신 routing·expert load imbalance·all-to-all traffic이 생긴다. 이는 8장의 zero-skip과 다른 conditional-compute sparsity다. 재사용과 희소성은 다른 축이다 → 8장 [재사용과 희소성 구분](#재사용과-희소성-구분).

> 이 가이드의 정량 모델은 inference 중심이다. Training에서는 saved activation·gradient·optimizer state·activation checkpointing·collective가 추가되므로 같은 byte 장부에 넣어 다시 계산해야 한다.

#### LLM 병목 진단 체크리스트

1. prefill과 decode를 분리했는가?
2. batch/token rows B와 weight precision으로 weight-only OI 상한을 계산했는가?
3. KV cache의 L·B·T·H_kv·D_head·precision을 모두 넣었는가?
4. capacity 문제(PagedAttention)와 per-step traffic 문제(FlashAttention/MQA/GQA)를 구분했는가?
5. device를 넘는 collective/all-to-all byte를 포함했는가?

#### 체크포인트

1. **(계산형)** INT8 weight linear layer에서 decode token row `B=8`을 함께 처리할 때, activation/output/KV를 제외한 weight-only OI 상한은?

<details><summary>정답 1</summary>

`2B/s_w = 2×8/1 = 16 ops/B` (경계: 선택한 weight read 경계). activation·output·KV traffic을 분모에 더하면 실제 OI는 이보다 낮다.

</details>

2. **(개념형)** KV cache의 "capacity 문제"와 "per-step traffic 문제"는 각각 어떤 기법이 다루며, 왜 서로 다른 경계인가?

<details><summary>정답 2</summary>

capacity 문제는 KV를 담을 메모리 allocation·fragmentation이다. 이는 PagedAttention이 다룬다(allocator 경계). per-step traffic 문제는 매 decode step이 참조하는 K/V byte다. 이는 FlashAttention(중간 I/O)·MQA/GQA(`H_kv` 축소)가 다룬다(attention read/write 경계). 하나는 "얼마나 담나", 다른 하나는 "step마다 얼마나 읽나"다. 그래서 성립하는 경계가 다르다.

</details>

---

## Part V. 학습 닫기

> 로드맵·문제은행·최종 과제로, 앞에서 배운 경계 회계를 스스로 계산해 검증한다.

### 10. 학습 로드맵과 자기 점검

- **장점 키워드:** `계산 중심 학습` · `자기 검증` · `경계·단위 일관성`
- **단점·한계 키워드:** `제품별 구현 차이 생략` · `실측·프로파일링 별도 필요` · `model/workload 변화 의존`

논문 수를 채우기보다, 각 session에서 계산 가능한 산출물을 하나씩 남기는 편이 낫다.

#### 10.1 학습 로드맵

| Session | 읽을 장 | 해야 할 일 | 통과 기준 |
|---:|---|---|---|
| 1 | 0~1장 | 공통 CONV의 tensor 크기·MAC·DRAM byte 장부 작성 | 162 MAC, 324 ops, 이상적 158B와 weight 9× traffic 감소를 재현 |
| 2 | 2장 | loop nest에서 W/I/O reuse loop를 표시하고 WS·OS·RS·NLR 비교 | stationary를 계층·기간 상대적으로 설명 |
| 3 | 3장 | 임의 peak/BW로 ridge를 계산하고 64×64 GEMM 두 mapping 비교 | 경계·ops convention·상한을 빠뜨리지 않음 |
| 4 | 5~8장 | buffering·PIM·fusion·sparsity마다 "줄인 byte/새 비용" 2열 표 작성 | 네 기법을 모두 재사용이라고 부르지 않음 |
| 5 | 9장 | 자신의 LLM shape로 weight-only OI와 KV capacity 계산 | prefill/decode, capacity/traffic을 분리 |
| 6 | 4장+원문 | Eyeriss→Sze→TPU→MAESTRO→Timeloop 순으로 질문을 갖고 읽기 | 교육 순서와 역사적 인용 관계를 구분 |

원문 질문은 다음처럼 잡는다.

- **Eyeriss**: 어떤 access count와 cost를 곱하며 RS는 어느 계층에서 어떤 reuse를 만드는가?
- **Sze 서베이**: taxonomy가 설명하는 것과 생략하는 mapping parameter는 무엇인가?
- **TPU v1**: weight·activation·partial sum이 각각 어느 저장소와 경계를 지나는가?
- **MAESTRO**: data-centric directive에서 temporal/spatial reuse가 어떻게 드러나는가?
- **Timeloop**: workload·architecture·mapping·constraints가 어떻게 분리되며 delta가 access count가 되는가?

#### 10.2 문제은행

각 문제는 특정 장의 대표 계산·구분을 재현한다. 아래 표는 어느 문제가 어느 장을 검증하는지 보여준다.

| 장 | 미니 체크포인트 | 10장 문제은행 |
|---:|:--:|---|
| 0 | ✔ | Q9 |
| 1 | ✔ | Q1, Q9 |
| 2 | ✔ | Q2 |
| 3 | ✔ | Q3 |
| 4 | ✔ | Q10 |
| 5 | ✔ | Q11 |
| 6 | ✔ | Q4 |
| 7 | ✔ | Q12 |
| 8 | ✔ | Q5 |
| 9 | ✔ | Q6, Q7, Q8 |
| 10 | (메타 장) | 로드맵·최종 과제 |

문제 4가 다루는 PIM 회계의 기준은 6장 [PIM 경계 회계](#pim-경계-회계)다.

**1. 공통 CONV의 weight traffic**  
18개 INT16 weight가 각각 9번 쓰인다. DRAM 재사용이 전혀 없을 때와 각 weight를 한 번만 가져올 때 weight read byte와 감소 배수는?

<details><summary>정답 1</summary>

`DRAM: 재사용 없음`은 `18×9×2=324B`, `온칩: 재사용 실현`은 `18×2=36B`다. 따라서 DRAM weight traffic은 9× 감소한다.

</details>

**2. 경계별 재사용**  
162번의 weight 논리 사용 동안 RF 상위 경계에서 weight를 총 54번 load했다. 그 경계의 평균 reuse factor는?

<details><summary>정답 2</summary>

`reuse=logical uses/accesses=162/54=3`이다. 같은 workload라도 DRAM 경계와 RF 경계의 reuse factor는 다를 수 있다.

</details>

**3. Roofline**  
peak 2 TOPS, DRAM bandwidth 200 GB/s인 장치에서 OI가 4 ops/B인 kernel의 ridge, 병목 분류, 성능 상한은?

<details><summary>정답 3</summary>

ridge는 `2×10^12 / 200×10^9 = 10 ops/B`. OI 4는 ridge보다 작으므로 DRAM-memory-bound roof에 있고 상한은 `4×200 GB/s=800 GOPS`다. 실제 성능은 이보다 낮을 수 있다.

</details>

**4. PIM byte 경계**  
6장의 1024×1024 INT8 GEMV에서 PIM이 자동으로 없앤다고 말할 수 없는 항목을 모두 고르라: `(a) W의 host-facing 이동, (b) memory cell 내부 W read, (c) x의 bank 배포, (d) 모든 동기화`.

<details><summary>정답 4</summary>

정답은 (b), (c), (d)다. 이 예에서 확실히 줄였다고 모델링한 것은 (a)의 host-facing W traffic뿐이다.

</details>

**5. Sparse break-even**  
dense 1,024개 INT16 값, nnz=256, 값당 2B index, header/pointer 128B라면 dense와 sparse byte 및 절감률은?

<details><summary>정답 5</summary>

Dense=`1024×2=2048B`. Sparse=`256×(2+2)+128=1152B`. `896B`, 즉 43.75% 감소다. decode·alignment 비용은 별도다.

</details>

**6. KV cache**  
`L=24, B=2, T=2048, H_kv=8, D_head=128, BF16`의 KV cache 용량은?

<details><summary>정답 6</summary>

`2×24×2×2048×8×128×2=402,653,184B=384MiB`다.

</details>

**7. Decode weight OI**  
INT8 weight linear layer에서 token row B=16을 함께 처리할 때 activation/output을 제외한 weight-only OI 상한은?

<details><summary>정답 7</summary>

`2B/s_w=2×16/1=32 ops/B`. activation·output·KV traffic을 넣으면 실제 OI는 더 낮다.

</details>

**8. 해법 분류**  
FlashAttention, GQA, PagedAttention을 각각 “attention intermediate I/O”, “KV tensor 크기”, “allocator fragmentation”에 연결하라.

<details><summary>정답 8</summary>

FlashAttention→attention intermediate I/O, GQA→KV tensor 크기, PagedAttention→allocator fragmentation. 실제 system은 세 기법을 함께 쓸 수 있다.

</details>

**9. 200× 에너지 계수의 성격**  
Eyeriss 비용 모델의 DRAM 접근 계수 200×에 대해, (a) 이 값이 모든 NPU에 통용되는 상수인지, (b) "weight 9개를 각각 DRAM에서 한 번씩 읽는 것"에 "200×를 한 번만 적용해도 되는지" 판단하라.

<details><summary>정답 9</summary>

(a) 아니다. 200×는 상용 65nm·16-bit Eyeriss 분석 모델에서 RF 대비 DRAM 접근당 상대 에너지 예시값(`1×/2×/6×/200×`)이며 공정·비트폭·접근 크기에 종속한다. 칩 실측값도 보편 상수도 아니다 → 1장 [계층별 접근 에너지 모델](#계층별-접근-에너지-모델).
(b) 안 된다. 200×는 접근 1회당 상대 에너지이므로 DRAM 접근 횟수만큼 곱해야 한다. weight 9개를 각각 읽으면 접근이 여러 번이고, "200× 한 번"은 접근 횟수와 접근당 에너지를 혼동한 것이다.

</details>

**10. 원문과 "먼저 답하려는 질문"**  
Eyeriss·Sze survey·TPU v1·MAESTRO·Timeloop을 각 논문이 먼저 답하려는 질문에 연결하고, 이 배열이 인용 계보인지 학습 순서인지 답하라.

<details><summary>정답 10</summary>

- **Eyeriss**: access count에 어떤 cost를 곱하고 RS가 어느 계층에서 reuse를 만드나.
- **Sze survey**: taxonomy가 설명·생략하는 mapping parameter는 무엇인가.
- **TPU v1**: weight/activation/partial sum이 어느 저장소·경계를 지나나.
- **MAESTRO**: directive에서 temporal/spatial reuse가 어떻게 드러나나.
- **Timeloop**: workload/arch/mapping/constraints 분리와 delta=access count.

이 배열은 개념을 쌓는 학습 순서이지 인용 계보가 아니다 → 4장 [연대와 인용 계보 구분](#연대와-인용-계보-구분).

</details>

**11. DianNao 계열을 설계축으로 구분**  
네 설계축 — (1) 어떤 tensor를 온칩에 두나, (2) SRAM인가 eDRAM인가, (3) single-node인가 multi-node인가, (4) 배치를 HW로 고정하나 ISA/compiler로 노출하나 — 로 DaDianNao·ShiDianNao·Cambricon을 구분하라.

<details><summary>정답 11</summary>

| 사례 | (1) 저장 tensor | (2) SRAM/eDRAM | (3) single/multi-node | (4) HW 고정 vs ISA/compiler |
|---|---|---|---|---|
| DaDianNao | synapse(weight) | eDRAM | multi-node | 원문 확인 필요(F10 미확정) |
| ShiDianNao | synapse(weight) | SRAM | 원문 확인 필요(F10 미확정) | 원문 확인 필요(F10 미확정) |
| Cambricon | 원문 확인 필요(F10 미확정) | 원문 확인 필요(F10 미확정) | 원문 확인 필요(F10 미확정) | ISA/compiler 노출 |

DaDianNao는 synapse(weight)를 여러 node의 eDRAM에 분산해(multi-node·eDRAM) model 전체를 담아 off-chip synapse fetch를 없앤다. ShiDianNao는 작은 CNN의 synapse를 on-chip SRAM에 두고 sensor 가까이 배치해(SRAM) input/output DRAM traffic을 줄인다. Cambricon은 scratchpad와 data-transfer를 ISA/compiler로 노출한다(축 4). DaDianNao의 축 (4), ShiDianNao의 축 (3)~(4), Cambricon의 축 (1)~(3)은 F10이 확정하지 않아 "원문 확인 필요"로 남긴다 — sensor 근접은 배치 위치이지 node 수의 명시가 아니며, Cambricon scratchpad는 범용 operand 저장이라 특정 tensor·매체·node 수가 F10 서술만으로는 고정되지 않는다. eDRAM residency는 저장 매체 선택이지 WS 같은 dataflow가 아니다.

</details>

**12. Fused-Layer halo required_bytes**  
stride=dilation=1, output tile `T_h=T_w=8`, conv `R=S=3`, `C=64` channel, element `b=2 B`일 때 producer feature-map을 온칩에 유지하려면 필요한 input byte와 output tile 대비 halo 증가분은? retention/recompute/reload 중 무엇을 택할지 판단 기준도 답하라.

<details><summary>정답 12</summary>

required input = `(T_h+R-1)(T_w+S-1)·C·b = 10×10×64×2 = 12,800 B`. output tile = `8×8×64×2 = 8,192 B`. halo 증가분 = `12,800−8,192 = 4,608 B`(온칩 fusion 경계에 유지할 추가 producer 영역).
경계 선택: 온칩 용량이 충분하면 retention, 재계산이 싸면 recompute, DRAM 대역이 여유면 reload → 7장 [fusion halo 모델](#fusion-halo-모델). 이 식은 stride=dilation=1 조건이며, 일반 stride/dilation에서는 달라진다.

</details>

#### 10.3 최종 설계 과제

임의의 CNN layer 또는 LLM decode layer 하나를 고르고 다음 한 장짜리 표를 만든다.

1. tensor shape·precision·총 ops
2. DRAM/HBM·SRAM·RF/accumulator·NoC 경계별 bytes
3. 각 tensor의 논리적 reuse와 실제 boundary reuse
4. peak compute·bandwidth·ridge·성능 상한
5. 적용할 최적화 한 가지와 줄어드는 bytes
6. 새로 생기는 area·metadata·recompute·collective 비용

어느 숫자든 workload·precision·boundary·baseline 중 하나가 빠지면 과제를 완료한 것으로 보지 않는다.

---

## 용어집

| 용어 | 이 문서에서의 뜻 |
|---|---|
| **PE** | MAC와 작은 local storage를 포함하는 processing element; 메모리 계층 자체가 아님 |
| **RF / accumulator** | PE에 가장 가까운 operand/partial-sum 저장소 |
| **Global Buffer / scratchpad** | 여러 PE가 공유하며 명시적 schedule로 tile을 두는 온칩 SRAM |
| **NoC** | PE와 buffer 사이 multicast·forwarding·reduction을 운반하는 on-chip network |
| **Tile** | 제한된 저장소에 맞게 loop/tensor를 나눈 조각 |
| **Temporal reuse** | 한 저장소가 값을 여러 시간 단계 보유하며 반복 사용 |
| **Spatial reuse** | 한 번 공급한 값을 여러 PE가 multicast/forwarding으로 공유 |
| **Dataflow** | loop order·tiling·spatial mapping·storage bypass를 합친 실행 매핑 |
| **Stationary** | 특정 계층과 loop 구간에서 tensor 이동을 피한다는 상대적 표현 |
| **Partial sum (psum)** | reduction이 끝나기 전 누적 중인 output 값 |
| **Operational intensity (OI)** | 선택한 경계를 지난 byte당 ops |
| **Ridge point** | `peak compute / peak bandwidth`; memory/compute roof가 만나는 OI |
| **Halo** | 인접 tile의 receptive field가 겹치는 영역 → 7장 [fusion halo 모델](#fusion-halo-모델) |
| **PIM** | compute를 memory 근처/내부로 옮겨 특정 장거리 operand traffic을 줄이는 구조. DRAM 기준으로 PNM·digital PIM·analog PIM을 연산 위치에 따라 구분한다 → 6장 [PNM·digital PIM·analog PIM](#pnmdigital-pimanalog-pim은-무엇이-다른가), [PIM 경계 회계](#pim-경계-회계) |
| **Prefill / decode** | prompt token 병렬 처리 / 새 token을 한 단계씩 생성하는 inference phase |
| **KV cache** | autoregressive attention이 이전 token의 key/value를 재계산하지 않도록 저장한 tensor |
| **MHA / MQA / GQA** | KV head를 query head별 / 하나 / 여러 group으로 두는 attention 구성 |
| **Metadata** | sparse value의 위치, block, pointer 등을 나타내는 부가 정보 |
| **Systolic array** | PE 사이에서 operand·psum을 규칙적인 박자로 이웃에 전달해 shared storage 접근 일부를 local communication으로 바꾸는 배열 구조 → 3장 [Systolic Array와 Roofline Model](#3-systolic-array와-roofline-model) |
| **Roofline** | 선택한 경계의 OI와 peak compute/bandwidth로 memory-bound/compute-bound 상한을 그리는 모델(예측이 아닌 상한) → 3장 [Roofline 상한 해석](#roofline-상한-해석) |
| **Reuse factor (reuse(t,l))** | 경계 `l`에서 tensor `t`의 `logical_uses/accesses` 비율 → 2장 [reuse 인수 정의](#reuse-인수-정의) |
| **Boundary (경계)** | traffic을 산정할 때 고정해야 하는 저장 계층 사이의 접근 기준선(RF·global buffer·DRAM 등); 서로 다른 경계의 byte는 섞지 않는다 |
| **Producer / consumer (fusion)** | 앞 layer(producer)의 intermediate activation을 DRAM에 쓰지 않고 온칩에서 뒤 layer(consumer)에 바로 넘기는 관계 → 7장 [producer intermediate 원리](#producer-intermediate-원리) |
| **Retention / recompute / reload** | fusion halo를 처리하는 세 선택지: SRAM에 보존 / 필요할 때 재계산 / 상위 경계에서 다시 읽기 → 7장 [fusion halo 모델](#fusion-halo-모델) |
| **Sparsity levers (reuse/avoid/compress)** | 이동·연산을 줄이는 서로 다른 축: 값 재사용, 0 연산 건너뛰기(avoid), nonzero+metadata만 옮기기(compress) → 8장 [재사용과 희소성 구분](#재사용과-희소성-구분) |
| **Weight-only OI** | activation/output/KV traffic을 제외하고 weight byte만으로 구한 연산강도 상한(`2B/s_w`); 실제 OI는 이보다 낮음 → 9장 [Transformer/LLM](#9-transformerllm--prefilldecodeattentionkv-cache) |
| **Continuous batching** | decode 단계의 여러 request를 묶어 batch B와 weight reuse를 높이는 서빙 기법; request별 스케줄링 지연·KV capacity를 함께 고려해야 함 |

---

## 참고자료 전체 목록

### 원본 아카이브(README) 수록 자료 (48건)

이 표는 기존 README의 수집 목록을 보존한 것이다. 포함 여부는 내용 검증 등급이 아니며, 본문의 정량 주장은 가능한 한 원 논문 링크로 별도 확인했다. 일부 2차 자료·오래된 mirror는 접속 제한이나 URL 변경 가능성이 있다.

| 제목 | 링크 | 섹션 |
|---|---|---|
| Eyeriss: Energy-Efficient Reconfigurable Accelerator for Deep CNNs | https://courses.cs.washington.edu/courses/cse550/21au/papers/CSE550.Eyeriss.pdf | 논문 · 서베이 (Core) |
| Efficient Processing of DNNs: A Tutorial and Survey | https://arxiv.org/abs/1703.09039 | 논문 · 서베이 (Core) |
| In-Datacenter Performance Analysis of a TPU | https://arxiv.org/abs/1704.04760 | 논문 · 서베이 (Core) |
| MAESTRO: Understanding Reuse, Performance, and HW Cost of DNN Dataflows | https://arxiv.org/abs/1805.02566 | 논문 · 서베이 (Core) |
| Timeloop: A Systematic Approach to DNN Accelerator Evaluation | https://accelergy.mit.edu/timeloop.pdf | 논문 · 서베이 (Core) |
| Interstellar: Using Halide's Scheduling Language to Analyze DNN Accelerators | https://www.researchgate.net/publication/339918527_Interstellar_Using_Halide's_Scheduling_Language_to_Analyze_DNN_Accelerators | 논문 · 서베이 (Core) |
| Roofline-Model-Based DSE for Dataflow Techniques of CNN Accelerators | https://www.researchgate.net/publication/346920047_Roofline-Model-Based_Design_Space_Exploration_for_Dataflow_Techniques_of_CNN_Accelerators | 논문 · 서베이 (Core) |
| A Survey on DL Hardware Accelerators for Heterogeneous HPC Platforms | https://arxiv.org/abs/2306.15552 | 논문 · 서베이 (Core) |
| FlexNPU: dataflow-aware flexible DL accelerator for edge | https://www.frontiersin.org/journals/high-performance-computing/articles/10.3389/fhpcp.2025.1570210/full | 논문 · 서베이 (Core) |
| eIQ Neutron: Edge-AI Inference with Integrated NPU | https://arxiv.org/abs/2509.14388 | 논문 · 서베이 (Core) |
| DNN Accelerator Architectures — MICRO Tutorial (4/9) | https://eems.mit.edu/wp-content/uploads/2016/11/Tutorial-on-DNN-4-of-9-DNN-Accelerator-Architectures.pdf | 논문 · 서베이 (Core) |
| 오프칩 메모리 접근이 NPU 시스템 성능에 끼치는 영향 분석 | https://s-space.snu.ac.kr/handle/10371/183385 | 블로그 · 아티클 (Explainer) |
| Read Paper: Eyeriss | https://singularitykchen.github.io/blog/2019/12/29/Read-Paper-Eyeriss-An-Energy-Efficient-Reconfigurable-Accelerator-for-DNN/ | 블로그 · 아티클 (Explainer) |
| Roofline Model Lab Part 3: Tiling & Access Patterns | https://medium.com/@preeti.vinayakray/roofline-model-lab-part-3-tiling-access-patterns-real-accelerator-tools-ce9a0fbe4565 | 블로그 · 아티클 (Explainer) |
| AI Architecture 15. Systolic Array의 핵심 | https://rtlearner.com/ai-architecture-15-systolic-array-architecture/ | 블로그 · 아티클 (Explainer) |
| AI Architecture 13. Roofline Model Analysis | https://rtlearner.com/en/ai-architecture-13-roofline-model-analysis/ | 블로그 · 아티클 (Explainer) |
| 연산 가속기 아키텍처: NPU·GPU·TPU 구조 비교 | https://wikidocs.net/280863 | 블로그 · 아티클 (Explainer) |
| Systolic Array와 파이프라이닝 설계 | https://wikidocs.net/280864 | 블로그 · 아티클 (Explainer) |
| NPU (Neural Processing Unit) | https://blog.skby.net/npu-neural-processing-unit/ | 블로그 · 아티클 (Explainer) |
| NPU로 sLM 서빙하기 | https://tech.ktcloud.com/entry/NPU%EB%A1%9C-sLM-%EC%84%9C%EB%B9%99%ED%95%98%EA%B8%B0-%EC%83%88%EB%A1%9C%EC%9A%B4-%EA%B0%80%EB%8A%A5%EC%84%B1-%ED%83%90%EA%B5%AC | 블로그 · 아티클 (Explainer) |
| Tech \| AI Chip (2) TPU | https://wagu.substack.com/p/tech-ai-chip-2-tpu | 블로그 · 아티클 (Explainer) |
| 인공지능 PC 기반 NPU의 기술적 필연성 | https://brunch.co.kr/@kid008/1192 | 블로그 · 아티클 (Explainer) |
| Memory Is the New Bottleneck in AI Semiconductors | https://www.globalxetfs.com/articles/memory-is-the-new-bottleneck-in-ai-semiconductors | 블로그 · 아티클 (Explainer) |
| DianNao | https://users.cs.duke.edu/~lkw34/papers/diannao-asplos2014.pdf | 5. 온칩 buffering의 초기 대표 사례 |
| DaDianNao | https://people.cs.pitt.edu/~znati/Courses/cs2001/05-Student%20Presentations/FY18-Presentation/Group%204/p609-chen.pdf | 5. 온칩 buffering의 초기 대표 사례 |
| ShiDianNao | https://www.epfl.ch/labs/lap/wp-content/uploads/2018/05/DuJun15_ShiDianNaoShiftingVisionProcessingCloserToTheSensor_ISCA15.pdf | 5. 온칩 buffering의 초기 대표 사례 |
| Cambricon (ISA) | https://reconfigdeeplearning.wordpress.com/wp-content/uploads/2017/02/2016-isca_cambricon-an-instruction-set-architecture-for-neural-networks_cyj.pdf | 5. 온칩 buffering의 초기 대표 사례 |
| PuDianNao | https://dl.acm.org/doi/10.1145/2694344.2694358 | 5. 온칩 buffering의 초기 대표 사례 |
| DianNao Family (서베이) | https://dl.acm.org/doi/10.1145/2996864 | 5. 온칩 buffering의 초기 대표 사례 |
| TETRIS | https://dl.acm.org/doi/10.1145/3037697.3037702 | 6. PIM — 장거리 operand 이동 감소 |
| Neurocube | https://doi.org/10.1109/ISCA.2016.41 | 6. PIM — 장거리 operand 이동 감소 |
| Samsung HBM-PIM / FIMDRAM | https://news.samsung.com/global/samsung-develops-industrys-first-high-bandwidth-memory-with-ai-processing-power | 6. PIM — 장거리 operand 이동 감소 |
| PRIME | https://cseweb.ucsd.edu/~jzhao/files/PRIME_isca2016.pdf | 6. PIM — 장거리 operand 이동 감소 |
| Neural Cache | https://arxiv.org/abs/1805.03718 | 6. PIM — 장거리 operand 이동 감소 |
| PIMfused | https://arxiv.org/abs/2511.07985 | 6. PIM — 장거리 operand 이동 감소 |
| Fused-Layer CNN Accelerators | https://compas.cs.stonybrook.edu/~mferdman/downloads.php/MICRO16_Fused_Layer_CNN_Accelerators.pdf | 7. Fused-Layer·Cross-Layer — 중간 특징맵을 온칩에 유지 |
| LoopTree | https://arxiv.org/abs/2409.13625 | 7. Fused-Layer·Cross-Layer — 중간 특징맵을 온칩에 유지 |
| Tangram | https://mast.stanford.edu/pubs/tangram_optimized_coarse_grained_dataflow_for_scalable_nn_accelerators/ | 7. Fused-Layer·Cross-Layer — 중간 특징맵을 온칩에 유지 |
| Shortcut Mining | https://web.engr.oregonstate.edu/~chenliz/publications/2019_HPCA_Shortcut%20Mining.pdf | 7. Fused-Layer·Cross-Layer — 중간 특징맵을 온칩에 유지 |
| ShortcutFusion | https://arxiv.org/abs/2106.08167 | 7. Fused-Layer·Cross-Layer — 중간 특징맵을 온칩에 유지 |
| DNNFuser | https://arxiv.org/abs/2201.11218 | 7. Fused-Layer·Cross-Layer — 중간 특징맵을 온칩에 유지 |
| Fast and Fusiest (FFM) | https://arxiv.org/abs/2602.15166 | 7. Fused-Layer·Cross-Layer — 중간 특징맵을 온칩에 유지 |
| SCNN | https://arxiv.org/abs/1708.04485 | 8. Sparse·Compression — 이동량·연산량 감소 |
| EIE | https://arxiv.org/abs/1602.01528 | 8. Sparse·Compression — 이동량·연산량 감소 |
| Cnvlutin | https://dl.acm.org/doi/10.1145/3007787.3001138 | 8. Sparse·Compression — 이동량·연산량 감소 |
| Cambricon-X | https://doi.org/10.1109/MICRO.2016.7783723 | 8. Sparse·Compression — 이동량·연산량 감소 |
| Cambricon-S | https://dl.acm.org/doi/10.1109/MICRO.2018.00011 | 8. Sparse·Compression — 이동량·연산량 감소 |
| Eyeriss v2 | https://arxiv.org/abs/1807.07928 | 8. Sparse·Compression — 이동량·연산량 감소 |

*(4장의 Eyeriss·Sze 서베이·TPU·MAESTRO·Timeloop은 위 Core 5건과 같은 자료다.)*

### 이 가이드에서 추가한 핵심 원문 (12건)

| 제목 | 링크 | 사용 위치 |
|---|---|---|
| Roofline | https://escholarship.org/uc/item/5tz795vq | 3장 성능 상한 |
| Efficiently Scaling Transformer Inference | https://arxiv.org/abs/2211.05102 | 9장 prefill/decode |
| FlashAttention | https://arxiv.org/abs/2205.14135 | 9장 attention I/O |
| FLAT | https://arxiv.org/abs/2107.06419 | 9장 attention dataflow |
| Multi-Query Attention | https://arxiv.org/abs/1911.02150 | 9장 KV head 공유 |
| Grouped-Query Attention | https://arxiv.org/abs/2305.13245 | 9장 KV head group |
| PagedAttention | https://arxiv.org/abs/2309.06180 | 9장 KV allocation |
| Megatron-LM | https://arxiv.org/abs/1909.08053 | 9장 device 간 collective |
| Switch Transformer | https://arxiv.org/abs/2101.03961 | 9장 conditional sparsity |
| Newton: A DRAM-maker's Accelerator-in-Memory Architecture | https://microarch.org/micro53/papers/738300a372.pdf | 6장 DRAM bank·sense amplifier 기준 PIM 분류 |
| Near-Memory Processing in Action: Accelerating Personalized Recommendation with AxDIMM | https://doi.org/10.1109/MM.2021.3097700 | 6장 PNM/NMP 사례 |
| DynaPlasia: An eDRAM In-Memory Computing-Based Reconfigurable Spatial Accelerator | https://doi.org/10.1109/JSSC.2023.3319962 | 6장 eDRAM analog IMC 사례 |

### 이 가이드에서 추가한 초심자용 기초 자료 (6건)

| 제목 | 링크 | 설명 |
|---|---|---|
| How AI Chips Work - Inside an NPU (EcrioniX) | https://ecrionix.org/how-ai-chips-work-npu/ | MAC 연산을 acc += A×B 로 정의하고 PE를 조립 라인 작업자에, 시스톨릭 어레이를 심장 박동에 비유해 설명하는 완전 초심자용 NPU 개론 자료 |
| 메모리 계층 구조 - 나무위키 | https://namu.wiki/w/%EB%A9%94%EB%AA%A8%EB%A6%AC%20%EA%B3%84%EC%B8%B5%20%EA%B5%AC%EC%A1%B0 | 레지스터/cache(SRAM)/메인메모리(DRAM)의 속도-용량-가격 trade-off를 설명 |
| CNN, Convolutional Neural Network 요약 (taewan.kim) | http://taewan.kim/post/cnn/ | 컨볼루션의 필터/스트라이드/패딩/피처맵을 그림으로 설명하는 CNN 기초 자료 |
| 메모리 계층과 캐싱 뽀개기 (velog, eddy_song) | https://velog.io/@eddy_song/memory-hierarchy | 메모리 계층과 caching 원리를 초심자 눈높이로 설명 |
| AI Architecture 7. MLP와 메모리 장벽(Memory Wall) - RTLearner | https://rtlearner.com/ai-architecture-7-mlp-layer-memory-wall/ | Memory Wall 개념을 MLP 레이어 관점에서 설명 |
| PIM (Processing In Memory) & PIM의 분류(PNM / Digital PIM / Analog PIM) - Song 전자공학 | https://blog.naver.com/songsite123/223496788503 | 6장의 PIM 입문 흐름과 대표 도판 출발점. 블로그의 정성 비교는 Newton 등 원자료와 대조해 조건을 붙여 사용 |
