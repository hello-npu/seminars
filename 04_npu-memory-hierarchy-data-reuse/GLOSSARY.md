# STUDY_GUIDE 학습 용어 사전

이 파일은 [04_npu-memory-hierarchy-data-reuse.md](04_npu-memory-hierarchy-data-reuse.md)를 읽으면서 실제로 질문했거나 이해하기 어렵다고 밝힌 용어·약어·개념을 누적해서 기록한다. 문서의 모든 전문용어를 복제하는 사전이 아니라, 질문을 바탕으로 설명을 보완하는 개인 학습 기록이다.

## 기록 원칙

- 같은 용어는 하나의 항목에서 계속 보완한다.
- 설명은 원어보다 쉬운 한국어 의미를 먼저 이해할 수 있게 작성한다.
- 질문 기록은 한국 표준시 날짜와 함께 남긴다.
- 문장 표현에 대한 단순 교정 요청은 포함하지 않고, 의미를 질문한 용어와 개념만 기록한다.

## 빠른 찾기

- [병기](#병기)
- [MAC](#mac)
- [TOPS (Tera Operations Per Second)](#tops-tera-operations-per-second)
- [GOPS (Giga Operations Per Second)](#gops-giga-operations-per-second)
- [N_l](#n_l)
- [65nm 예시 에너지](#65nm-예시-에너지)
- [Stationary](#stationary)
- [Roofline](#roofline)
- [OI (Operational Intensity)](#oi-operational-intensity)
- [Ridge point (Ridge)](#ridge-point-ridge)
- [PE](#pe)
- [RF](#rf)
- [GB (Global Buffer)](#gb-global-buffer)
- [NoC (Network-on-Chip)](#noc-network-on-chip)
- [SRAM](#sram)
- [DRAM](#dram)
- [HBM](#hbm)
- [Bank (메모리 뱅크)](#bank-메모리-뱅크)
- [오프칩 (off-chip)](#오프칩-off-chip)
- [WS (Weight-Stationary)](#ws-weight-stationary)
- [OS (Output-Stationary)](#os-output-stationary)
- [RS (Row-Stationary)](#rs-row-stationary)
- [NLR (No-Local-Reuse)](#nlr-no-local-reuse)
- [CONV (Convolution)](#conv-convolution)
- [Weight tensor `W[k,c,r,s]`](#weight-tensor-wkcrs)
- [정수 정밀도 (INT16, INT32)](#정수-정밀도-int16-int32)
- [GEMM](#gemm)
- [Feature map](#feature-map)
- [ifmap](#ifmap)
- [Accumulator](#accumulator)
- [Operand](#operand)
- [Partial sum (psum)](#partial-sum-psum)
- [Reduction](#reduction)
- [Tiling](#tiling)
- [Fusion](#fusion)
- [Sparsity](#sparsity)
- [상각 (Amortization)](#상각-amortization)
- [PIM](#pim)
- [폰 노이만 구조 (Von Neumann architecture)](#폰-노이만-구조-von-neumann-architecture)

## 병기

- **한자와 의미:** 병기(倂記), 둘 이상의 표기를 함께 적는다는 뜻이다.
- **쉬운 설명:** 정식 명칭과 약어 또는 원어와 번역어를 처음에 나란히 적는 방식이다.
- **문서 맥락:** `partial sum(psum)`처럼 정식 명칭과 약어를 함께 소개한 뒤, 이후에는 `psum`만 사용하는 표기 규칙을 설명할 때 쓰였다. 현재 `04_npu-memory-hierarchy-data-reuse.md`에서는 더 쉬운 표현인 `함께 표기하고`로 수정했다.
- **질문 기록:** 2026-07-24 — “병기가 무슨 의미인지 알려줘.”

## MAC

- **정식 명칭:** Multiply-Accumulate
- **한국어 의미:** 곱셈-누산 연산
- **쉬운 설명:** 두 값을 곱한 결과를 기존 값에 계속 더하는 연산이다. `누적값 = 누적값 + (입력값 × 가중치)`로 나타낼 수 있다.
- **문서 맥락:** `04_npu-memory-hierarchy-data-reuse.md`는 별도 표시가 없으면 곱셈 1회와 덧셈 1회를 합친 `1 MAC`을 `2 ops`로 계산한다. 여기서 `ops`는 연산 횟수(operations)를 뜻한다.
- **단위 변환 예:** 공통 CONV에는 `N·K·P·Q·C·R·S = 1×2×3×3×1×3×3 = 162 MAC`이 필요하다. 앞의 `N·K·P·Q=18`은 output 원소 수이고, 뒤의 `C·R·S=9`는 output 원소 하나에 필요한 MAC 수다. MAC 하나마다 `weight×input` 곱셈 1회와 그 결과를 psum에 더하는 덧셈 1회를 수행하므로 `162 MAC × 2 ops/MAC = 324 ops`다. `162×2`는 MAC 횟수를 ops 횟수로 바꾸는 계산이지, MAC 자체를 두 번 실행한다는 뜻이 아니다.
- **주의:** 논문이나 하드웨어 사양에 따라 `1 MAC=1 operation`으로 세기도 하고 `1 MAC=2 ops`로 세기도 한다. 서로 다른 성능 수치를 비교할 때는 어떤 convention을 사용했는지 먼저 맞춰야 한다. 이 가이드의 기본 convention은 `1 MAC=2 ops`다.
- **질문 기록:** 2026-07-24 — “MAC이 무슨 뜻이야?”
- **질문 기록:** 2026-08-05 — “`162 MAC = 324 ops`에서 왜 `162×2`를 하는가?”
- **질문 기록:** 2026-08-06 — “공통 CONV 예제의 `N·K·P·Q·C·R·S`와 MAC·ops를 포함한 모든 표기의 의미는?”

## TOPS (Tera Operations Per Second)

- **정식 명칭:** Tera Operations Per Second
- **한국어 의미:** 초당 1조 회 연산
- **약어 해석:** `T`는 `tera=10¹²`, `OPS`는 `Operations Per Second`를 뜻한다. 따라서 `1 TOPS=10¹² ops/s=1,000 GOPS`다. 여기서 `GOPS`는 Giga Operations Per Second로 초당 10억 회 연산을 뜻한다.
- **쉬운 설명:** NPU가 1초 동안 처리할 수 있는 연산 횟수를 나타내는 처리량 단위다. 자동차의 최고 속도처럼 하드웨어의 계산 능력을 표시하지만, 보통 사양표의 TOPS는 모든 연산기가 완전히 사용된다고 가정한 peak 성능이다.
- **MAC/s와의 관계:** TOPS로 바꾸려면 MAC 한 번을 몇 ops로 세는지 먼저 정해야 한다. `TMAC/s`는 Tera MACs Per Second로 초당 1조 MAC을 뜻한다. 이 가이드의 기본 규칙인 `1 MAC=2 ops`에서는 `1 TMAC/s=2 TOPS`이고 `1 TOPS=0.5 TMAC/s`다. 어떤 문헌이 `1 MAC=1 operation`으로 세면 같은 MAC 처리량도 TOPS 숫자가 다르게 표시되므로 convention을 확인해야 한다.
- **문서 예:** TPU v1의 peak MAC rate `45.8752 TMAC/s`를 이 가이드의 `2 ops/MAC` 규칙으로 바꾸면 `45.8752×2=91.7504 TOPS`, 약 `92 TOPS`다.
- **비교할 때의 주의:** TOPS 숫자만으로 실제 모델 성능을 판단할 수 없다. INT8·INT4·FP16처럼 정밀도가 다르면 한 cycle에 처리하는 연산 수가 달라지고, 실제 성능은 PE 이용률, 메모리 대역폭, dataflow, sparsity 조건과 workload shape 때문에 peak보다 낮을 수 있다. 따라서 같은 연산 종류·정밀도·ops 계산 규칙인지 확인해야 한다.
- **Roofline에서의 역할:** Roofline 식의 `peak compute [ops/s]`에 해당한다. 예를 들어 `1 TOPS`와 `100 GB/s`를 사용하면 ridge point는 `10 ops/B`다. 자세한 계산은 `04_npu-memory-hierarchy-data-reuse.md`의 [Roofline 상한 해석](04_npu-memory-hierarchy-data-reuse.md#roofline-상한-해석)을 참조한다.
- **질문 기록:** 2026-08-12 — “TOPS는 어떤 full name의 약자인가?”

## GOPS (Giga Operations Per Second)

- **정식 명칭:** Giga Operations Per Second
- **한국어 의미:** 초당 10억 회 연산
- **약어 해석:** `G`는 `giga=10⁹`, `OPS`는 `Operations Per Second`를 뜻한다. 따라서 `1 GOPS=10⁹ ops/s`다.
- **TOPS와의 관계:** `tera=10¹²`, `giga=10⁹`이므로 `1 TOPS=1,000 GOPS`이고 `1 GOPS=0.001 TOPS`다. 예를 들어 `400 GOPS=0.4 TOPS`이며, 더 큰 단위에 대한 설명은 [TOPS](#tops-tera-operations-per-second)를 참조한다.
- **MAC/s와의 관계:** `GMAC/s`는 Giga MACs Per Second로 초당 10억 MAC을 뜻한다. 이 가이드의 `1 MAC=2 ops` 규칙에서는 `1 GMAC/s=2 GOPS`다. 문헌이 MAC 한 번을 operation 한 번으로 세는 경우도 있으므로 변환 전에 ops convention을 확인해야 한다.
- **Roofline 예:** DRAM bandwidth가 `100 GB/s`이고 kernel의 DRAM 기준 OI가 `4 ops/B`이면 메모리 성능 상한은 `100 GB/s×4 ops/B=400 GOPS=0.4 TOPS`다.
- **비교할 때의 주의:** GOPS도 보통 peak 또는 상한 처리량을 표현하는 단위다. 실제 성능은 메모리 대역폭, PE 이용률, 정밀도와 workload shape 때문에 더 낮을 수 있으므로, 숫자를 비교할 때 연산 종류·정밀도·ops 계산 규칙을 함께 확인해야 한다.
- **문서 맥락:** `04_npu-memory-hierarchy-data-reuse.md`의 [Roofline 상한 해석](04_npu-memory-hierarchy-data-reuse.md#roofline-상한-해석)에서 bandwidth와 OI를 곱해 얻는 성능 상한을 GOPS 또는 TOPS로 표현한다.
- **질문 기록:** 2026-08-12 — “GOPS가 무엇인지도 추가해 달라.”

## N_l

- **정식 표기:** `N_l` (`l`은 경계 또는 메모리 계층을 구분하는 아래첨자)
- **한국어 의미:** 경계 `l`에서 이동하거나 접근한 고정된 크기의 값이 총 몇 개인지 센 횟수
- **기호 해석:** `N`은 개수, `l`은 DRAM↔온칩 SRAM·온칩 SRAM↔RF·RF↔MAC처럼 지금 비용을 계산하는 위치를 가리킨다. 따라서 같은 데이터라도 어느 경계를 보느냐에 따라 `N_l`이 달라진다.
- **쉬운 설명:** 창고에서 같은 재료 한 봉지를 한 번 가져오면 창고 경계의 횟수는 1이다. 그 재료를 작업대에 네 번 다시 가져오면 작업대 경계에서는 4이고, 손으로 여덟 번 집어 사용하면 가장 가까운 접근 횟수는 8이다. 서로 다른 재료가 몇 종류인지 세는 것이 아니라 **실제로 이동하거나 읽은 사건을 모두 세는 값**이다.
- **간단한 예:** 16-bit weight 하나를 DRAM에서 온칩 SRAM으로 한 번 가져오고, SRAM에서 RF로 네 번 재로드하며, RF에서 MAC이 여덟 번 읽었다면 `N_DRAM↔SRAM=1`, `N_SRAM↔RF=4`, `N_RF-read=8`이다. 같은 weight 하나를 사용했지만 접근 경계와 반복 횟수가 달라 세 값이 서로 다르다.
- **“동일 폭”의 의미:** `16-bit 값 9개`처럼 한 번에 세는 값의 크기를 같게 맞춘다는 뜻이다. 16-bit weight와 32-bit psum을 같은 `N_l`에 단순히 섞으면 값 하나당 에너지 `e_l`의 기준이 달라진다. 비트 폭이 다르면 폭별로 `N_l`과 `e_l`을 따로 계산하는 것이 안전하다.
- **문서 맥락:** `E_move ≈ Σ_l N_l × e_l`에서 각 경계의 접근 횟수 `N_l`에 그 경계의 값 하나당 에너지 `e_l`을 곱한 뒤 모두 더한다. 예를 들어 16-bit weight 9개를 DRAM에서 읽으면 그 DRAM 경계의 `N_l`은 9이며, 아홉 개를 한 묶음으로 보고 1로 세면 안 된다. 원래 식은 `04_npu-memory-hierarchy-data-reuse.md`의 [계층별 접근 에너지 모델](04_npu-memory-hierarchy-data-reuse.md#계층별-접근-에너지-모델)을 참조한다.
- **질문 기록:** 2026-08-05 — “`N_l: 경계 l에서 이동하거나 접근한 동일 폭의 값 개수`를 어떻게 이해해야 하는가?”

## 65nm 예시 에너지

- **정식 명칭:** 65 nanometer semiconductor process energy model
- **한국어 의미:** 65nm 반도체 공정 조건을 바탕으로 만든 접근당 상대 에너지 예시
- **쉬운 설명:** `65nm`는 에너지의 크기가 아니라 반도체를 만들 때 사용한 공정 세대의 이름이다. 공정·전압·회로·메모리 크기가 바뀌면 접근 에너지도 달라지므로, 어떤 조건에서 얻은 수치인지 표시하기 위해 붙인다. 모든 회로의 실제 길이가 정확히 65nm라는 뜻은 아니다.
- **수치 해석:** Eyeriss 분석은 동일한 16-bit 값 하나를 RF에서 읽는 비용을 `1×`로 놓고, inter-PE 이동은 `2×`, global buffer 접근은 `6×`, DRAM 접근은 `200×`인 상대 비용 모델을 사용했다. `200×`는 200 joule 같은 절대 에너지 단위가 아니라 **이 모델에서 DRAM 접근 한 번이 기준 RF 접근 한 번보다 약 200배 비싸다고 둔 계수**다.
- **`200×`에 포함된 범위:** Eyeriss의 원문 Table IV는 상용 65nm 공정 조건에서 DRAM·global buffer·array·RF 계층의 접근 비용을 비교한다. 원문은 DRAM과 global buffer 항목에 저장소 접근과 입출력 FIFO 비용을 합산했다고 밝힌다. 따라서 `200×`를 단순한 물리적 거리 한 항목으로 분해해서 읽으면 안 되며, DRAM 계층 접근에 관련된 여러 비용을 묶은 조건부 모델로 읽어야 한다.
- **문서 예제:** 재사용하지 않아 16-bit weight를 DRAM에서 162번 읽으면 DRAM 항목은 `162×200=32,400` 상대 단위다. 각 weight를 한 번씩만 읽어 18번 접근하면 `18×200=3,600` 상대 단위다. 두 값의 비율은 `32,400/3,600=9`이므로 DRAM 항목이 9배 줄어든다. 이것은 DRAM 부분만 비교한 값이며 RF·NoC 비용은 별도로 더해야 한다.
- **`162−18=144`의 의미:** 전체 weight 사용은 162회지만 서로 다른 weight는 18개다. 각 weight의 첫 사용을 위해 DRAM에서 한 번씩 가져오는 18회를 빼면, 이미 가져온 값을 다시 사용하는 횟수는 `162−18=144회`다. weight 하나씩 보면 `9회 사용−최초 1회=8회 재사용`이고, 전체로는 `18개×8회=144회`와 같다.
- **이미지의 GB·RF 계산:** 재사용하지 않는 경우는 `162×200=32,400`이다. 최초 18개만 DRAM에서 가져오고 나머지 144회를 Global Buffer(GB)에서 읽는다고 단순화하면 `18×200+144×6=4,464`, RF에서 읽는다고 단순화하면 `18×200+144×1=3,744`가 된다. 여기서 `6`과 `1`은 계산으로 새로 나온 수가 아니라 Eyeriss의 조건부 상대 접근 에너지 표에서 가져온 `GB=6×`, `RF=1×` 계수다. 이 문맥의 GB는 gigabyte가 아니라 Global Buffer다.
- **위 식의 한계:** 이 식은 첫 18회는 DRAM 비용만, 이후 144회는 GB 또는 RF 비용만 부과하는 **재사용 효과 설명용 단순 모델**이다. 실제 계층에서는 DRAM에서 온 weight를 GB·RF에 쓰고 다시 읽는 접근, 계층 사이 이동, array·NoC 비용도 생긴다. 실제 에너지를 구하려면 `E_move≈Σ_l N_l×e_l`처럼 각 경계의 접근 횟수를 따로 세어 모두 더해야 하므로 `4,464`와 `3,744`를 실제 칩의 정확한 총에너지로 사용하면 안 된다.
- **이 비교의 의도:** 두 경우 모두 같은 CONV를 수행하므로 weight 사용 횟수와 MAC 수는 같다. 달라지는 것은 같은 weight를 매번 DRAM에서 다시 가져오는지, 한 번 가져온 뒤 온칩 SRAM이나 RF에서 반복 사용하는지다. 따라서 `9×`는 **weight의 DRAM 접근 에너지 항목만 줄어든 비율**이며, NPU 전체 에너지나 실행 시간이 반드시 9배 좋아진다는 뜻은 아니다.
- **주의:** 이 `200×`는 모든 NPU·DRAM·HBM에 적용되는 상수가 아니다. 공정 세대, bit width, SRAM 크기, 배선, 패키징과 메모리 종류가 달라지면 상대 비용도 다시 구해야 한다.
- **문서 맥락:** `04_npu-memory-hierarchy-data-reuse.md`의 [계층별 접근 에너지 모델](04_npu-memory-hierarchy-data-reuse.md#계층별-접근-에너지-모델)에서 사용하는 조건부 비교 모델이다.
- **질문 기록:** 2026-08-05 — “`65nm 예시 에너지`는 무슨 뜻인가?”
- **질문 기록:** 2026-08-11 — “공통 CONV 예제의 `162×200` 대 `18×200` 비교는 어떤 의도인가?”
- **질문 기록:** 2026-08-12 — “DRAM의 상대 에너지가 큰 이유는 연산 칩과 멀기 때문뿐인가?”
- **질문 기록:** 2026-08-14 — “재사용 에너지 계산에서 `162−18`과 GB·RF에 곱하는 `6`, `1`은 어떻게 나온 값인가?”

## Stationary

- **한국어 의미:** 고정된, 한곳에 머무르는
- **쉬운 설명:** NPU dataflow에서는 특정 데이터를 처리 장치 가까이에 일정 시간 유지하여 반복적인 데이터 이동을 줄이는 방식을 뜻한다.
- **문서 맥락:** 완전히 움직이지 않는다는 절대적인 의미가 아니다. 특정 메모리 계층과 연산 구간을 기준으로 한 상대적인 표현이다. Weight-Stationary는 가중치, Output-Stationary는 출력 누적값을 가까운 저장소에 유지한다.
- **질문 기록:** 2026-07-24 — “Stationary 의미.”

## Roofline

- **정식 명칭:** Roofline model
- **한국어 의미:** 연산 성능의 상한을 지붕 모양의 선으로 나타내는 성능 분석 모델
- **한 문장 결론:** 어떤 연산의 속도가 **데이터를 가져오는 속도에 막히는지**, 아니면 **MAC 같은 연산기의 최대 계산 속도에 막히는지**를 구분하는 성능 상한 모델이다. 두 한계 중 더 낮은 값이 그 연산의 지붕, 즉 넘을 수 없는 상한이 된다.
- **그래프의 축:** 가로축은 연산강도(OI, Operational Intensity)로 `선택한 메모리 경계를 지난 데이터 1 B당 몇 ops를 수행했는가`를 나타낸다. 세로축은 초당 연산 성능으로 `GOPS`나 `TOPS`를 사용한다. 오른쪽으로 갈수록 같은 데이터를 더 많이 재사용한다는 뜻이다.
- **두 개의 지붕:** `메모리 대역폭 × OI`는 데이터 공급 속도로 정해지는 **기울어진 지붕**이고, 장치의 peak compute는 연산기 수와 동작 속도로 정해지는 **수평 지붕**이다. 두 선을 함께 그리면 비스듬한 선과 수평선의 윗경계가 지붕처럼 보여 Roofline이라고 부른다.
- **핵심 관계:** `달성 가능 성능 ≤ min(peak compute, peak bandwidth × OI)`다. `min`은 두 값 중 작은 값을 고른다는 뜻이다. 데이터가 아무리 빨리 공급돼도 연산기 최대 속도를 넘을 수 없고, 연산기가 아무리 많아도 데이터가 늦게 도착하면 기다려야 하기 때문이다.
- **수식을 오른쪽부터 읽기:** 먼저 `OI_L×Peak Bandwidth_L`로 선택한 메모리 경계 `L`이 데이터를 공급해 만들 수 있는 성능 상한을 구한다. 그 값과 하드웨어 연산기의 최대 성능인 `Peak Compute`를 비교한 뒤, `min(...)`으로 더 작은 값을 고른다. 그 작은 값이 현재 kernel이 넘을 수 없는 Roofline 상한이다.
- **각 기호의 뜻:** `Peak Compute`는 연산기의 최대 처리량 `[ops/s]`, `OI_L`은 경계 `L`을 이동한 byte당 연산량 `[ops/B]`, `Peak Bandwidth_L`은 그 경계가 초당 옮길 수 있는 데이터량 `[B/s]`다. 따라서 `(ops/B)×(B/s)=ops/s`가 되어 두 항을 같은 성능 단위로 비교할 수 있다.
- **`≤`인 이유:** `=`는 이상적으로 상한에 정확히 도달했을 때만 성립한다. 실제 성능은 PE 미활용, pipeline fill/drain, bank conflict, dependency와 제어 비용 때문에 더 낮을 수 있으므로 `달성 가능 성능은 상한보다 작거나 같다`는 `≤`를 사용한다.
- **숫자로 보는 예:** peak compute가 `1 TOPS=1,000 GOPS`, DRAM peak bandwidth가 `100 GB/s`인 가상 NPU를 생각한다. 두 지붕이 만나는 ridge point는 `1 TOPS ÷ 100 GB/s = 10 ops/B`다.
  - 어떤 kernel의 DRAM 기준 OI가 `4 ops/B`이면 메모리 지붕은 `100 GB/s × 4 ops/B = 400 GOPS`다. 연산 지붕 `1,000 GOPS`보다 낮으므로 상한은 `400 GOPS`이고 **memory-bound**다.
  - OI가 `20 ops/B`이면 메모리 지붕은 `2,000 GOPS`지만 연산 지붕은 `1,000 GOPS`다. 더 낮은 `1,000 GOPS`가 상한이므로 **compute-bound**다.
- **최적화와의 관계:** tiling이나 데이터 재사용으로 DRAM에서 옮기는 byte 수를 줄이면 `OI=ops/Byte`가 커져 그래프의 점이 오른쪽으로 이동한다. 그러면 memory-bound 상한이 높아지고, ridge point를 넘으면 병목이 연산기로 바뀔 수 있다. 다만 systolic array 자체가 Roofline은 아니다. systolic array나 dataflow는 데이터 이동량을 바꾸는 설계이고, Roofline은 그 결과의 병목을 판정하는 분석 도구다.
- **주의할 점:** Roofline은 실제 성능을 정확히 맞히는 예측기가 아니라 **이론적 상한**이다. 실제 성능은 PE 이용률, pipeline bubble, bank conflict, dependency와 제어 비용 때문에 이 선보다 낮을 수 있다. 또한 DRAM 기준 OI에는 DRAM bandwidth를, SRAM 기준 OI에는 같은 SRAM 경계의 bandwidth를 사용해야 하며 서로 다른 경계를 섞으면 안 된다.
- **문서 맥락:** `04_npu-memory-hierarchy-data-reuse.md`의 [3. Systolic Array와 Roofline Model](04_npu-memory-hierarchy-data-reuse.md#3-systolic-array와-roofline-model)에서는 systolic array로 데이터 이동을 바꾼 뒤에도 남는 병목을 이 모델로 판정한다. 자세한 식과 경계 선택은 [Roofline 상한 해석](04_npu-memory-hierarchy-data-reuse.md#roofline-상한-해석)을 참조한다.
- **질문 기록:** 2026-07-24 — “Roofline의 의미는?”
- **질문 기록:** 2026-08-04 — “`04_npu-memory-hierarchy-data-reuse.md` 문서에서 말하는 Roofline은 무엇인가?”
- **질문 기록:** 2026-08-12 — “3. Systolic Array와 Roofline Model에서 Roofline Model은 무엇인가?”
- **질문 기록:** 2026-08-12 — “`달성 가능 성능 ≤ min(Peak Compute, OI_L × Peak Bandwidth_L)`은 무슨 의미인가?”

## OI (Operational Intensity)

- **정식 명칭:** Operational Intensity
- **한국어 의미:** 연산강도
- **쉬운 설명:** 선택한 메모리 경계에서 데이터 `1 B`를 옮기는 동안 연산을 몇 번 수행했는지를 나타내는 비율이다. 같은 데이터를 가까운 메모리에 보관해 여러 번 재사용하면 멀리서 옮기는 byte는 줄어들고 OI는 커진다.
- **식과 기호:** `OI_L = 총 연산량 [ops] ÷ 경계 L을 지난 데이터량 [B]`다. `L`은 DRAM↔NPU chip, global buffer↔PE, RF↔MAC처럼 지금 측정하는 데이터 이동 경계다. `ops`는 연산 횟수, `B`는 byte이므로 단위는 `ops/B`다. 초당 속도를 뜻하는 `ops/s`와는 다르다.
- **공통 CONV 예:** 이 가이드의 CONV는 `162 MAC=324 ops`를 수행한다. input·weight를 DRAM에서 한 번씩 읽고 최종 output을 한 번 쓰는 이상적 DRAM traffic이 `158 B`이면 `OI_DRAM=324 ops÷158 B≈2.05 ops/B`다. 이는 DRAM 경계를 지난 byte당 평균 약 2.05 ops를 수행했다는 뜻이지, 모든 개별 byte가 정확히 2.05번 사용된다는 뜻은 아니다.
- **재사용과의 관계:** 연산량이 같은데 tiling이나 온칩 재사용으로 DRAM traffic을 절반으로 줄이면 분모가 절반이 되어 DRAM 기준 OI는 두 배가 된다. 반대로 tile 재로드나 psum spill로 traffic이 늘면 OI는 낮아진다.
- **Roofline에서의 역할:** Roofline의 가로축이 OI다. 선택한 경계의 성능 상한은 `peak bandwidth_L×OI_L`로 계산하며, `ridge point=peak compute÷peak bandwidth_L`보다 OI가 낮으면 memory-bound, 높으면 compute-bound 상한에 놓인다.
- **경계 주의:** 같은 연산이라도 DRAM traffic, global-buffer traffic, RF access가 서로 다르므로 경계별 OI도 다르다. `DRAM 기준 OI`를 `SRAM bandwidth`와 곱하는 식으로 서로 다른 경계를 섞으면 잘못된 Roofline 결과가 나온다.
- **문서 맥락:** `04_npu-memory-hierarchy-data-reuse.md`의 [Roofline 상한 해석](04_npu-memory-hierarchy-data-reuse.md#roofline-상한-해석)에서 Roofline 수식의 가로축으로 사용한다. `324 ops÷158 B` 계산은 [공통 CONV 트래픽 예제](04_npu-memory-hierarchy-data-reuse.md#공통-conv-트래픽-예제)를 참조한다.
- **질문 기록:** 2026-08-12 — “Roofline 상한 해석에서 OI는 무엇인가?”

## Ridge point (Ridge)

- **정식 명칭:** Ridge point in the Roofline model
- **한국어 의미:** 메모리 공급 한계와 연산기 처리 한계가 만나는 기준 OI
- **쉬운 설명:** Roofline 그래프의 기울어진 메모리 지붕과 수평인 연산 지붕이 만나는 지점이다. 현재 작업의 OI가 이 지점보다 왼쪽인지 오른쪽인지 비교하면, Roofline 모델에서 어떤 자원이 먼저 성능을 제한하는지 알 수 있다.
- **식과 단위:** `Ridge_L = peak compute [ops/s] ÷ peak bandwidth_L [B/s]`다. 초당 단위가 약분되므로 ridge point의 단위는 성능인 `ops/s`가 아니라 OI와 같은 `ops/B`다. `L`은 DRAM↔chip이나 global buffer↔PE처럼 선택한 메모리 경계다.
- **숫자로 보는 예:** peak compute가 `1 TOPS=1×10¹² ops/s`, DRAM peak bandwidth가 `100 GB/s=100×10⁹ B/s`이면 `Ridge_DRAM=1×10¹²÷100×10⁹=10 ops/B`다. OI가 정확히 `10 ops/B`일 때 메모리 지붕도 `100 GB/s×10 ops/B=1 TOPS`가 되어 연산 지붕과 만난다.
- **OI와 비교:** OI는 주로 **workload와 mapping이 만든 현재 위치**이고, ridge point는 **선택한 장치와 메모리 경계가 정한 전환 기준**이다. 같은 하드웨어·정밀도·경계에서는 OI를 ridge point와 비교해 `OI<Ridge`이면 memory-bound, `OI>Ridge`이면 compute-bound 상한으로 분류한다.
- **경계 주의:** DRAM bandwidth로 구한 `Ridge_DRAM`에는 DRAM 기준 OI를 비교해야 한다. SRAM bandwidth로 구한 ridge point와 DRAM 기준 OI를 섞으면 안 된다. 메모리 계층별 bandwidth를 모두 그리는 확장 Roofline에서는 DRAM·SRAM 등 경계마다 서로 다른 ridge point가 생길 수 있다.
- **상한 모델이라는 한계:** ridge point는 실제 실행 중 병목이 정확히 바뀌는 측정값이 아니라 Roofline의 이상적인 전환점이다. 실제 성능은 PE 미활용, pipeline bubble, bank conflict 같은 요인으로 두 지붕보다 낮을 수 있다.
- **문서 맥락:** `04_npu-memory-hierarchy-data-reuse.md`의 [Roofline 상한 해석](04_npu-memory-hierarchy-data-reuse.md#roofline-상한-해석)에서 `Ridge_L=Peak Compute÷Peak Bandwidth_L`로 계산하고, `OI_L<Ridge_L`인지 검사해 병목을 분류한다.
- **질문 기록:** 2026-08-12 — “그러면 Ridge는 무엇인가?”

## PE

- **정식 명칭:** Processing Element
- **한국어 의미:** 연산 요소 또는 연산 유닛
- **쉬운 설명:** NPU 안에서 실제 계산을 나누어 맡는 작은 작업자와 같다. PE 하나는 weight와 activation을 곱하고 그 결과를 누적하는 일부 작업을 처리하며, NPU는 많은 PE를 동시에 동작시켜 큰 CONV나 GEMM을 빠르게 계산한다. 일반적으로 PE에는 MAC 회로, 계산에 바로 쓸 값을 두는 RF, 중간 누적값을 보관하는 accumulator가 포함되거나 바로 가까이에 연결된다. 구체적인 구성은 NPU마다 다를 수 있다.
- **문서 맥락:** 구조도의 `NoC · PE array`는 여러 PE를 격자나 배열 형태로 배치하고 NoC(Network-on-Chip, 칩 내부 통신망)로 연결한 계산 영역이다. `PE-local RF`는 각 PE가 사용할 데이터를 가까이 보관하는 저장소를 뜻한다. PE 자체는 저장 계층이 아니라 계산을 수행하는 장치다. 자세한 위치 관계는 `04_npu-memory-hierarchy-data-reuse.md`의 [저장 위치와 이동 경로 분리](04_npu-memory-hierarchy-data-reuse.md#저장-위치와-이동-경로-분리)를 참조한다.
- **질문 기록:** 2026-07-24 — “PE 내부 RF/accumulator가 뭐고 operand·psum이 뭐야?”
- **질문 기록:** 2026-08-05 — “구조도에서 PE란 무엇을 뜻하는가?”

## RF

- **정식 명칭:** Register File
- **한국어 의미:** 여러 레지스터를 묶은 초소형 저장소
- **쉬운 설명:** PE가 곧바로 계산에 사용할 가중치와 입력값 등을 잠시 보관하는 매우 작고 빠른 저장 공간이다. 용량은 작지만 MAC 회로와 가까워 큰 SRAM이나 DRAM보다 빠르고 적은 에너지로 접근할 수 있다.
- **문서 맥락:** `PE 내부 RF`는 여러 PE가 함께 사용하는 온칩 SRAM보다 더 작고 각 PE에 가까운 로컬 저장소를 가리킨다.
- **질문 기록:** 2026-07-24 — “PE 내부 RF/accumulator가 뭐고 operand·psum이 뭐야?”
- **질문 기록:** 2026-08-04 — “RF·SRAM·DRAM/HBM 등 선수 지식 용어의 정의는?”

## GB (Global Buffer)

- **정식 명칭:** Global Buffer
- **한국어 의미:** 여러 PE가 함께 사용하는 전역 공유 버퍼
- **쉬운 설명:** 여러 작업자(PE)가 함께 쓰는 공용 작업대와 같다. DRAM/HBM에서 가져온 input·weight tile이나 계산 중인 partial sum(psum)을 잠시 보관하고 여러 PE에 나누어 준다. 보통 칩 안의 SRAM으로 구현하며, 각 PE 안의 RF보다 크지만 접근은 더 느리고 에너지도 더 든다. 반대로 오프칩 DRAM/HBM보다는 작지만 가깝고 빠르다.
- **매핑 표 맥락:** `04_npu-memory-hierarchy-data-reuse.md`의 [WS OS RS NLR 매핑 표](04_npu-memory-hierarchy-data-reuse.md#ws-os-rs-nlr-매핑-표)에서 `array/GB`는 PE 배열 또는 global buffer에서 psum을 모아 더하거나 임시 보관할 수 있다는 뜻이고, `RF/array/GB`는 weight와 input의 재사용이 RF뿐 아니라 PE 배열의 전달 경로나 global buffer에서도 일어날 수 있다는 뜻이다.
- **단위와 구분:** 이 표의 `GB`는 저장 장치 이름인 **Global Buffer**다. `100 GB/s`처럼 숫자와 `/s`가 붙을 때의 `GB`는 **gigabyte(기가바이트)**이므로 서로 다른 뜻이다.
- **질문 기록:** 2026-08-12 — “WS OS RS NLR 매핑 표에서 GB는 무엇인가?”

## NoC (Network-on-Chip)

- **정식 명칭:** Network-on-Chip
- **한국어 의미:** 칩 내부 통신망
- **쉬운 설명:** NPU 칩 안에서 데이터가 이동하는 도로망과 같다. Global Buffer(GB)에 있는 input·weight를 필요한 PE의 RF로 보내거나, PE가 만든 partial sum(psum)을 다른 PE나 accumulator 쪽으로 전달한다.
- **메모리와의 차이:** RF·SRAM·GB·DRAM은 값을 보관하는 **저장 위치**이고, NoC는 그 위치와 여러 PE 사이에서 값을 나르는 **이동 경로**다. NoC 자체를 RF나 SRAM처럼 데이터를 오래 보관하는 메모리 계층으로 세면 안 된다. router와 FIFO가 전송 중 값을 잠시 잡아 둘 수는 있지만 주목적은 통신이다.
- **주요 전송 방식:** 한 PE에만 보내는 unicast, 같은 값을 여러 PE에 함께 보내는 multicast·broadcast, 이웃 PE로 넘기는 forwarding, 여러 PE의 psum을 모으는 reduction 등을 지원할 수 있다. 어떤 기능과 연결 형태를 갖는지는 NPU 설계마다 다르다.
- **공통 CONV 예제:** GB에 보관된 `3×3` weight나 `5×5` ifmap의 일부를 PE로 전달할 때 NoC를 지난다. 같은 weight를 여러 PE가 필요하면 multicast로 한 번에 나누어 보낼 수 있다. 전체 수학적 계산인 `162 MAC`은 변하지 않지만, NoC가 값을 몇 번·몇 hop 전달하는지에 따라 이동량·에너지·대기 시간이 달라진다.
- **성능·에너지 주의:** NoC의 link 폭, router 수, topology, multicast·reduction 지원과 traffic 혼잡에 따라 성능이 달라진다. Eyeriss의 `Array/inter-PE=2×`는 특정 65nm 분석 모델의 조건부 값이므로 모든 NoC 전송을 항상 `2×`로 계산하면 안 된다.
- **문서 맥락:** `04_npu-memory-hierarchy-data-reuse.md`의 [저장 위치와 이동 경로 분리](04_npu-memory-hierarchy-data-reuse.md#저장-위치와-이동-경로-분리)에서 온칩 Global Buffer와 PE-local RF·PE array를 연결하는 이동 경로로 사용한다.
- **질문 기록:** 2026-08-14 — “NoC란 무엇인가?”

## Accumulator

- **한국어 의미:** 누산기 또는 누적값 저장소
- **쉬운 설명:** 곱셈 결과를 이전 합계에 계속 더하면서 현재까지의 합을 보관하는 회로와 저장 공간이다. 예를 들어 `누적값 = 누적값 + (입력값 × 가중치)`에서 `누적값`을 보관하고 갱신한다.
- **문서 맥락:** RF와 accumulator는 모두 PE에 가까운 로컬 저장소이지만 항상 같은 장치는 아니다. RF는 여러 입력 데이터를 보관하는 범용 저장소이고, accumulator는 계산 중인 합계를 보관하는 데 특화될 수 있다.
- **질문 기록:** 2026-07-24 — “PE 내부 RF/accumulator가 뭐고 operand·psum이 뭐야?”

## Operand

- **한국어 의미:** 연산에 사용되는 입력값
- **쉬운 설명:** 덧셈이나 곱셈 같은 계산의 재료가 되는 값이다. `입력값 × 가중치`에서는 입력값과 가중치가 곱셈의 operand다.
- **문서 맥락:** NPU 문맥에서는 주로 activation과 weight를 뜻한다. 이 값들을 RF에 가까이 두면 같은 데이터를 다시 가져오는 비용을 줄일 수 있다.
- **질문 기록:** 2026-07-24 — “PE 내부 RF/accumulator가 뭐고 operand·psum이 뭐야?”

## Partial sum (psum)

- **한국어 의미:** 계산이 끝나기 전의 중간 누적값
- **쉬운 설명:** 여러 곱셈 결과를 더하는 도중에 만들어진 임시 합계다. 예를 들어 `2×3 + 4×5`에서 첫 계산 뒤의 `6`은 psum이고, 두 번째 결과까지 더한 `26`이 최종 출력이다.
- **문서 맥락:** accumulator가 psum을 보관하면서 새로운 곱셈 결과를 계속 더한다. 필요한 곱셈 결과를 모두 더하기 전까지는 최종 output이 아니다.
- **CONV 의사코드에서의 흐름:** 바깥 반복문이 새로운 output 원소 `O[n,k,p,q]`를 선택할 때마다 `psum=0`으로 초기화한다. 안쪽의 `c,r,s` 반복문이 `W[k,c,r,s]×I[n,c,p+r,q+s]`를 하나씩 계산해 psum에 더한다. 모든 `c,r,s` 조합을 처리한 뒤에만 `O[n,k,p,q]=psum`으로 최종 output 원소를 저장한다. 다음 output 위치로 이동하면 psum은 다시 0에서 시작한다.
- **질문 기록:** 2026-07-24 — “PE 내부 RF/accumulator가 뭐고 operand·psum이 뭐야?”
- **질문 기록:** 2026-08-04 — “partial sum을 포함한 선수 지식 용어의 정의는?”
- **질문 기록:** 2026-08-11 — “CONV 반복문에서 `psum=0`, `psum+=...`, `O[n,k,p,q]=psum`은 어떤 순서로 동작하는가?”

## Reduction

- **정식 명칭:** Reduction operation
- **한국어 의미:** 여러 값을 하나의 값으로 합치는 연산
- **쉬운 설명:** 여러 숫자를 더하거나 최댓값을 고르는 것처럼, 여러 입력을 최종 결과 하나로 줄이는 계산이다. 이 CONV 의사코드에서는 여러 `weight×input` 곱셈 결과를 모두 더해 output 원소 하나로 만드는 합산이 reduction이다.
- **공통 예제:** `C=1`, `R=S=3`이므로 output 한 칸마다 `C×R×S=1×3×3=9`개의 곱셈 결과가 생긴다. `c,r,s` 반복문은 이 9개 값을 psum에 차례로 더해 최종 output 한 개로 줄인다. output은 총 `N×K×P×Q=18개`이므로 이 9항 reduction을 18번 수행하고 전체 MAC 수는 `18×9=162`다.
- **하드웨어 맥락:** 수학적으로는 단순한 합이지만, 여러 PE가 곱셈을 나눠 수행하면 각 PE의 psum을 한곳에 모으는 NoC 통신과 accumulator 접근이 필요할 수 있다. 따라서 reduction의 수학적 결과와 실제 데이터 이동 비용은 구분해 계산한다.
- **문서 맥락:** `04_npu-memory-hierarchy-data-reuse.md`의 [데이터 재사용과 데이터플로우 Taxonomy](04_npu-memory-hierarchy-data-reuse.md#2-데이터-재사용과-데이터플로우-taxonomy-wsosrsnlr)에서 `for c,r,s`가 reduction 범위를 나타낸다.
- **질문 기록:** 2026-08-11 — “CONV 의사코드의 `# reduction`은 무엇을 뜻하는가?”

## SRAM

- **정식 명칭:** Static Random-Access Memory
- **한국어 의미:** 정적 임의 접근 메모리
- **쉬운 설명:** 전원이 공급되는 동안 주기적인 새로 고침 없이 값을 유지하는 빠른 메모리다. DRAM보다 빠르고 연산기 가까이에 둘 수 있지만, 같은 면적에 저장할 수 있는 용량은 더 작다.
- **문서 맥락:** NPU에서는 여러 PE가 공유하는 온칩 global buffer나 소프트웨어가 직접 관리하는 scratchpad로 흔히 사용한다. RF보다 크고 멀지만 오프칩 DRAM/HBM보다 가깝다. 자세한 위치는 `04_npu-memory-hierarchy-data-reuse.md`의 [저장 위치와 이동 경로 분리](04_npu-memory-hierarchy-data-reuse.md#저장-위치와-이동-경로-분리)를 참조한다.
- **질문 기록:** 2026-08-04 — “RF·SRAM·DRAM/HBM 등 선수 지식 용어의 정의는?”

## DRAM

- **정식 명칭:** Dynamic Random-Access Memory
- **한국어 의미:** 동적 임의 접근 메모리
- **쉬운 설명:** 작은 전하로 값을 저장하기 때문에 값이 사라지지 않도록 주기적으로 새로 고쳐야 하는 메모리다. SRAM보다 많은 데이터를 저장하기 좋지만 NPU 칩 밖에서 접근하면 전송 시간과 에너지 비용이 커진다.
- **결론:** 연산 칩에서 멀다는 것은 중요한 이유지만 전부는 아니다. 정확히는 **큰 DRAM array를 동작시키는 내부 비용과 오프칩 전송 경로의 비용이 함께 든다.** 여기서 거리는 단순한 미터 단위가 아니라 더 긴 배선, 더 큰 capacitance(전하를 저장하고 움직여야 하는 정도), 별도 chip 간 I/O 회로와 높은 신호 구동 비용을 포함하는 표현이다.
- **1. 행 활성화와 감지:** DRAM은 요청한 작은 값만 즉시 꺼내는 것이 아니라 먼저 bank(독립적으로 동작할 수 있는 메모리 구역)의 row(긴 cell 한 줄)를 활성화한다. wordline은 이 row를 선택하는 선이고, bitline은 cell의 작은 전하를 전달하는 선이다. sense amplifier(미세한 전압 차이를 감지해 0 또는 1로 키우는 회로)가 값을 읽어 row buffer에 유지하는 동안 이 긴 배선과 주변회로가 함께 동작한다.
- **2. 복원과 precharge:** cell의 작은 전하를 읽은 뒤에는 값을 안정적으로 복원(restoration)해야 한다. 다음 row를 열 수 있도록 bitline을 기준 전압으로 되돌리는 precharge도 필요하다. 즉 실제 접근은 단순한 `주소 선택 → 값 출력` 한 단계가 아니라 activation·restoration·precharge 같은 내부 동작을 포함한다.
- **3. 오프칩 I/O와 memory channel:** DRAM chip에서 나온 데이터는 I/O driver·PHY(Physical Interface, chip 사이 전기 신호를 송수신하는 회로)·package 배선·memory channel·NPU의 memory controller를 거친다. 이 경로의 배선 capacitance를 충전하고 신호를 충분한 전압으로 구동하며 clock·command/address·data 신호를 전달하는 데 에너지가 든다. 이것이 흔히 말하는 “멀어서 비싸다”의 구체적인 내용이다.
- **4. 큰 전송 단위:** NPU가 16-bit weight 하나만 원하더라도 DRAM은 row를 열고 정해진 burst(여러 데이터를 연속으로 묶어 보내는 전송 단위)로 데이터를 전송한다. 주변 데이터가 실제 계산에 쓰이지 않으면, 요청한 유효 byte보다 더 큰 내부·외부 동작 비용을 치른다. 연속 주소를 모아 row와 burst를 잘 활용하면 이 낭비를 줄일 수 있다.
- **5. refresh와 대기 전력:** DRAM cell의 전하는 누설되므로 읽기 요청이 없어도 주기적으로 refresh해야 한다. clock·주변회로·열린 row 같은 상태를 유지하는 대기 전력도 있다. 다만 이것은 일정 시간 동안의 DRAM 전체 에너지에 포함되는 항목이며, Eyeriss의 `16-bit 값 한 번 접근=200×` 같은 단순 접근당 계수와는 별도로 구분하는 것이 안전하다.
- **cell 자체에 대한 오해:** DRAM cell은 보통 SRAM cell보다 단순하고 작아서 높은 저장 밀도를 얻는다. DRAM이 비싼 이유를 “cell 회로가 복잡해서”라고 설명하면 틀린다. 에너지 차이는 작은 cell 하나보다 큰 array와 주변회로를 깨우고, 데이터를 chip 밖으로 전달하는 전체 접근 경로에서 주로 생긴다.
- **HBM도 같은가:** HBM은 넓고 짧은 인터페이스와 적층 구조를 사용해 일반적인 보드상의 DDR보다 bit당 I/O 에너지를 줄일 수 있다. 그래도 DRAM array의 activation·restoration·precharge·refresh와 PHY/전송 비용은 남으므로 RF나 작은 온칩 SRAM 접근과 같아지지는 않는다. 따라서 DDR의 특정 `200×`를 HBM에 그대로 적용해서는 안 된다.
- **접근 에너지와 bandwidth의 차이:** 접근 에너지는 값을 한 번 또는 1bit 옮길 때 드는 비용으로 `J/access`나 `pJ/bit`로 나타내고, bandwidth는 1초에 전달할 수 있는 양으로 `B/s`나 `GB/s`로 나타낸다. 따라서 둘은 같은 지표가 아니며, bandwidth가 낮기 때문에 자동으로 접근당 에너지가 높아지는 것도 아니다.
- **전력 예산을 통한 관계:** 실제로 초당 bandwidth를 계속 사용하려면 대략 `memory 동적 전력 ≈ bandwidth[bit/s] × energy/bit[J/bit]`가 필요하다. 고정된 memory 전력 한도에서는 `energy/bit`가 클수록 허용 가능한 최대 bandwidth가 작아진다. 반대로 같은 데이터를 처리할 때의 동적 에너지는 `이동 bit 수×energy/bit`, 전송 시간 하한은 `이동 byte 수÷유효 bandwidth`이므로, 재사용으로 이동량을 줄이면 에너지와 실행 시간 압력을 함께 낮출 수 있다.
- **NVIDIA Research의 GPU 전력 한도 예:** Fine-Grained DRAM 논문은 HBM2 접근을 약 `3.92pJ/bit`로 모델링하고, 이 값에서는 전통적인 약 60W DRAM 전력 예산으로 2TB/s를 넘기기 어렵고 4TB/s에는 약 120W 이상이 필요하다고 분석했다. 단순 계산도 `2TB/s×8×3.92pJ/bit≈62.7W`, `4TB/s×8×3.92pJ/bit≈125.4W`다. 이는 **bit당 이동 에너지가 peak bandwidth 확장의 전력 장벽**이 되는 경우다.
- **peak bandwidth와 effective bandwidth:** GPU 사양의 peak bandwidth는 memory 폭·전송률·channel 수로 정한 하드웨어 상한이고, kernel의 effective bandwidth는 실제 유효 byte를 실행 시간으로 나눈 값이다. 비연속 접근, 사용하지 않을 byte까지 포함한 transaction, 중복 load와 bank conflict가 있으면 peak가 높아도 effective bandwidth는 낮고 불필요한 bit 이동 에너지는 지불할 수 있다.
- **NVIDIA V100 kernel 사례:** CUDA 공식 가이드에서 V100 HBM2의 이론 peak는 `898GB/s`지만 단순 행렬곱 예제의 effective bandwidth는 `119.9GB/s`였다. shared memory로 tile을 재사용해 중복 global-memory transfer를 없애자 `195.5GB/s`가 되었다. 공식 문서가 직접 보고한 값은 bandwidth 개선이며, DRAM 동적 에너지 감소는 전송 bit 수가 줄었다는 사실과 위 `bit 수×energy/bit` 모델을 결합한 추론이다.
- **GPU가 사용하는 대응책:** A100은 HBM2 bandwidth를 `1,555GB/s`로 높이는 동시에 V100보다 거의 7배 큰 40MB L2 cache와 residency control을 넣어 재사용 데이터를 L2에 남기고 redundant DRAM traffic과 writeback을 줄였다. 즉 GPU는 DRAM bandwidth만 높이지 않고 cache·shared memory·coalescing으로 비싼 DRAM 접근 횟수도 함께 줄인다.
- **높은 bandwidth가 반드시 낮은 효율을 뜻하지 않는 반례:** AMD가 memory 전력 rail을 분리해 측정한 자사 GPU 결과에서는 GDDR5 기반 R9 290X가 `10.66GB/s/W`, HBM 기반 R9 Fury X가 `42.66GB/s/W`였다. 제조사 내부 측정이라는 한계가 있지만, 넓고 짧은 HBM interface처럼 `energy/bit`를 낮추면 bandwidth와 bandwidth당 전력 효율을 동시에 높일 수 있음을 보여 준다.
- **문서 맥락:** 모델의 weight와 activation을 보관하는 오프칩 backing store로 다룬다. dataflow와 tiling은 같은 데이터를 DRAM에서 반복해서 가져오는 일을 줄이는 것이 핵심 목표 중 하나다. 자세한 비교는 `04_npu-memory-hierarchy-data-reuse.md`의 [계층별 접근 에너지 모델](04_npu-memory-hierarchy-data-reuse.md#계층별-접근-에너지-모델)을 참조한다.
- **DRAM traffic과 저장 용량의 차이:** 공통 CONV의 고유한 weight는 18개이므로 weight tensor의 저장 용량은 `18×2B=36B`다. 그러나 온칩에 보관하지 않고 사용할 때마다 DRAM에서 다시 읽으면 같은 36B짜리 tensor를 아홉 번 전송하여 누적 traffic이 `36B×9=324B`가 된다. 즉 `324B`는 서로 다른 weight를 저장하는 용량이 아니라, 반복 전송까지 합한 DRAM 경계의 데이터 이동량이다.
- **근거 자료:** [Eyeriss ISCA 2016](https://eems.mit.edu/wp-content/uploads/2016/04/eyeriss_isca_2016.pdf)의 storage hierarchy 비용 모델, [Chang et al.의 DRAM 전압 연구](https://arxiv.org/abs/1705.10292)의 activation·restoration·precharge 설명, [Micron HBM2E 기술 자료](https://assets.micron.com/adobe/assets/urn%3Aaaid%3Aaem%3A275edf31-79e3-4b6c-8bbd-a233babe9281/renditions/original/as/micron-hbm2e-memory-wp.pdf)의 DRAM 동작, [NVIDIA Research의 Fine-Grained DRAM 논문](https://research.nvidia.com/sites/default/files/pubs/2017-10_Fine-Grained-DRAM%3A-Energy-Efficient/oconnor_and_chatterjee.micro2017.pdf)의 HBM2 `pJ/bit`·전력 한도, [NVIDIA CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)의 V100 bandwidth 실험, [NVIDIA A100 architecture whitepaper](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/nvidia-ampere-architecture-whitepaper.pdf)의 HBM2·L2 설계, [AMD의 HBM GPU 측정 공개 자료](https://ir.amd.com/financial-information/sec-filings/content/0000002488-15-000040/q215991.htm)를 참고한다.
- **질문 기록:** 2026-08-04 — “RF·SRAM·DRAM/HBM 등 선수 지식 용어의 정의는?”
- **질문 기록:** 2026-08-11 — “weight 저장량은 36B인데 DRAM 재사용이 없으면 왜 324B를 읽는가?”
- **질문 기록:** 2026-08-12 — “DRAM은 연산 칩과 멀어서만 에너지가 많이 드는가? 다른 원인은 무엇인가?”
- **질문 기록:** 2026-08-14 — “웹을 검색해 DRAM 접근 에너지가 큰 것과 bandwidth가 낮은 것의 관계를 GPU 사례로 설명해 달라.”

## HBM

- **정식 명칭:** High Bandwidth Memory
- **한국어 의미:** 고대역폭 메모리
- **쉬운 설명:** 여러 DRAM 칩을 수직으로 쌓고 매우 넓은 데이터 통로로 프로세서와 연결하여 한 번에 많은 데이터를 전송하는 메모리다.
- **문서 맥락:** 일반 DRAM보다 높은 대역폭을 제공할 수 있지만 여전히 RF와 온칩 SRAM보다 연산기에서 먼 저장 계층이다. 따라서 HBM을 사용하더라도 데이터 재사용과 이동량 감소가 필요하며, 문서의 DRAM `200×` 예시값을 HBM에 그대로 적용해서는 안 된다.
- **질문 기록:** 2026-08-04 — “RF·SRAM·DRAM/HBM 등 선수 지식 용어의 정의는?”

## Bank (메모리 뱅크)

- **정식 명칭:** Memory bank
- **한국어 의미:** 비교적 독립적으로 접근할 수 있도록 메모리를 나눈 저장 구역
- **쉬운 설명:** 하나의 큰 메모리를 여러 개의 작은 창구로 나눈 것이다. 은행 창구가 여러 개이면 서로 다른 창구에서 여러 고객을 동시에 처리할 수 있듯이, 서로 다른 bank에 들어 있는 데이터는 하드웨어가 허용하는 범위에서 동시에 읽거나 쓸 수 있다.
- **bank와 port의 차이:** bank는 데이터가 저장되는 **구역**이고, port는 그 구역에 접근하는 **출입구**다. 예를 들어 bank마다 한 개의 port만 있다면 같은 cycle에 같은 bank로 들어온 두 요청은 동시에 처리하지 못하고 하나가 기다려야 한다. 이것이 `bank conflict`(bank 충돌)다.
- **작은 예:** 4-bank SRAM에서 단순히 `bank 번호 = 주소 mod 4`로 배치한다고 가정하자. 주소 `0, 1, 2, 3`은 서로 다른 bank로 가므로 이상적으로 병렬 접근할 수 있다. 하지만 주소 `0`과 `4`는 둘 다 bank 0으로 가므로 같은 순간에 요청하면 충돌할 수 있다. 실제 주소와 bank의 대응 방식은 하드웨어마다 다르다.
- **DRAM 내부 경로:** 한 bank 안에서 cell array의 값은 bitline과 sense amplifier(작은 전압 차이를 0 또는 1로 판정하는 감지 증폭기)를 거쳐 row buffer에 잡힌다. bank의 column mux가 내보낼 부분을 고르면 데이터가 bank 밖에서 여러 bank가 공유하는 global bus와 external interface로 이동한다.
- **DRAM/HBM·PIM 맥락:** `near-bank PIM`은 연산 회로를 sense amplifier 직후의 bank 주변부 가까이에 두어 bank에 저장된 weight를 멀리 있는 연산 칩으로 반복 전송하는 일을 줄인다. 블로그 그림은 digital PIM을 bank 상자 안에 넣지만 Newton 논문 본문은 sense amplifier 직후이면서 bank 바깥이라고 표현하므로, `bank 안/밖` 표시는 출처마다 다를 수 있다. 공통 핵심은 **sense amplifier와 shared global bus 중 어느 경계에 연산기가 있는가**다. bank 내부 read, input 배포, 여러 bank의 psum reduction은 여전히 필요하다.
- **문서 맥락:** `04_npu-memory-hierarchy-data-reuse.md`의 `bank/port 충돌`은 요청이 같은 bank나 제한된 port에 몰려 기다리는 상황을 뜻한다. Cambricon prototype의 `4-bank scratchpad`는 SRAM을 네 구역으로 나눈 예이고, PIM의 `bank 불균형`은 데이터나 연산이 일부 bank에 몰려 다른 bank가 놀기 때문에 전체 병렬 대역폭을 쓰지 못하는 상황이다. 자세한 PIM 문맥은 [PIM 경계 회계](04_npu-memory-hierarchy-data-reuse.md#pim-경계-회계)를 참조한다.
- **질문 기록:** 2026-08-13 — “여기서 bank가 무엇인가?”
- **질문 기록:** 2026-08-13 — “질문한 bank는 `04_npu-memory-hierarchy-data-reuse.md` 6장 PIM 문맥의 bank이며, 블로그의 그림과 함께 다시 설명해 달라.”

## 오프칩 (off-chip)

- **정식 명칭:** Off-chip
- **한국어 의미:** 기준이 되는 연산 칩 바깥에 위치함
- **쉬운 설명:** NPU를 하나의 작업실이라고 보면, 온칩(on-chip)은 작업실 안에 있는 장치이고 오프칩은 작업실 밖에 있는 장치다. 오프칩의 데이터를 사용하려면 칩의 입출력 회로와 메모리 인터페이스를 지나 가져와야 하므로, 보통 칩 내부의 RF나 SRAM을 읽는 것보다 시간과 에너지가 더 든다.
- **문서 맥락:** 이 문서의 `오프칩 DRAM/HBM`은 NPU 연산 다이 바깥에 있는 메모리를 뜻한다. weight나 activation을 이 메모리에서 온칩 SRAM으로 가져오면 `DRAM traffic`이 발생한다. HBM처럼 NPU와 같은 패키지 안에 있더라도 별도의 메모리 다이에 있다면 NPU 다이를 기준으로는 오프칩일 수 있으므로, `오프칩`과 `패키지 밖`은 항상 같은 뜻이 아니다. 위치 관계는 `04_npu-memory-hierarchy-data-reuse.md`의 [저장 위치와 이동 경로 분리](04_npu-memory-hierarchy-data-reuse.md#저장-위치와-이동-경로-분리)를 참조한다.
- **질문 기록:** 2026-08-05 — “오프칩의 의미는?”

## WS (Weight-Stationary)

- **정식 명칭:** Weight-Stationary dataflow
- **한국어 의미:** 가중치 고정형 dataflow
- **쉬운 설명:** 선택한 weight 조각을 PE의 RF처럼 연산기 가까운 곳에 일정 시간 유지하여 같은 weight를 여러 계산에 다시 쓰는 방식이다.
- **문서 맥락:** weight 이동은 줄지만 input과 psum 이동이 커질 수 있다. `stationary`는 weight가 영원히 움직이지 않는다는 뜻이 아니라, 특정 tile과 메모리 계층을 기준으로 재로드를 줄인다는 뜻이다. 다른 dataflow와의 비교는 `04_npu-memory-hierarchy-data-reuse.md`의 [WS OS RS NLR 매핑 표](04_npu-memory-hierarchy-data-reuse.md#ws-os-rs-nlr-매핑-표)를 참조한다.
- **질문 기록:** 2026-08-04 — “WS·OS·RS·NLR dataflow의 정의는?”

## OS (Output-Stationary)

- **정식 명칭:** Output-Stationary dataflow
- **한국어 의미:** 출력 고정형 dataflow
- **쉬운 설명:** 하나의 output을 만드는 중간 누적값인 psum을 PE 가까이에 두고 필요한 곱셈 결과를 모두 더할 때까지 그 자리에서 갱신하는 방식이다.
- **문서 맥락:** psum의 반복적인 읽기와 쓰기를 줄일 수 있지만, weight와 input을 공급하는 대역폭은 별도로 확보해야 한다. 자세한 비교는 `04_npu-memory-hierarchy-data-reuse.md`의 [WS OS RS NLR 매핑 표](04_npu-memory-hierarchy-data-reuse.md#ws-os-rs-nlr-매핑-표)를 참조한다.
- **질문 기록:** 2026-08-04 — “WS·OS·RS·NLR dataflow의 정의는?”

## RS (Row-Stationary)

- **정식 명칭:** Row-Stationary dataflow
- **한국어 의미:** 행 고정형 dataflow
- **쉬운 설명:** convolution을 filter의 한 행과 그에 대응하는 input 행의 작은 1차원 작업으로 나누고, 이를 PE에 배치하여 filter·input·psum의 재사용을 함께 높이려는 방식이다.
- **문서 맥락:** Eyeriss가 제안한 대표 dataflow다. 특정 화살표 방향을 외우는 고정 배선이 아니라, 논리적인 1차원 convolution 작업을 실제 PE 수와 RF 용량에 맞게 배치하고 반복 실행하는 매핑으로 이해해야 한다. 자세한 설명은 `04_npu-memory-hierarchy-data-reuse.md`의 [RS를 사이클 그림보다 안전하게 이해하기](04_npu-memory-hierarchy-data-reuse.md#rs를-사이클-그림보다-안전하게-이해하기)를 참조한다.
- **질문 기록:** 2026-08-04 — “WS·OS·RS·NLR dataflow의 정의는?”

## NLR (No-Local-Reuse)

- **정식 명칭:** No-Local-Reuse dataflow
- **한국어 의미:** 로컬 재사용을 사용하지 않는 dataflow
- **쉬운 설명:** PE 안의 작은 RF에서는 값을 반복해서 보관하고 재사용하지 않고, 주로 더 큰 공유 buffer나 PE 사이 전달을 이용하는 방식이다.
- **문서 맥락:** 이름의 `No Reuse`는 모든 재사용이 없다는 뜻이 아니다. RF 수준의 로컬 재사용을 의도적으로 사용하지 않는다는 뜻이며, global buffer의 재사용, input 공유, PE 사이 psum 누적은 남을 수 있다. 자세한 비교는 `04_npu-memory-hierarchy-data-reuse.md`의 [WS OS RS NLR 매핑 표](04_npu-memory-hierarchy-data-reuse.md#ws-os-rs-nlr-매핑-표)를 참조한다.
- **질문 기록:** 2026-08-04 — “WS·OS·RS·NLR dataflow의 정의는?”

## CONV (Convolution)

- **정식 명칭:** Convolution
- **한국어 의미:** 합성곱
- **쉬운 설명:** 작은 filter를 입력 데이터 위에서 이동시키며, 겹치는 값끼리 곱한 결과를 더해 새로운 output feature map을 만드는 연산이다.
- **문서 맥락:** CNN에서 weight는 여러 출력 위치에, input은 서로 겹치는 여러 window에 사용되고, psum은 여러 곱셈 동안 갱신된다. 이 세 재사용 기회를 어떤 메모리 계층에서 실현할지가 dataflow의 핵심이다. 계산 예시는 `04_npu-memory-hierarchy-data-reuse.md`의 [공통 CONV 트래픽 예제](04_npu-memory-hierarchy-data-reuse.md#공통-conv-트래픽-예제)를 참조한다.
- **shape 기호:** `N`은 batch 크기, `C`는 input channel 수, `K`는 output channel이자 kernel/filter 수, `H·W`는 input의 높이·너비, `R·S`는 kernel의 높이·너비, `P·Q`는 output의 높이·너비다. 예제의 `N=1, C=1, K=2, H=W=5, R=S=3, P=Q=3`은 input shape `[N,C,H,W]=[1,1,5,5]`, weight shape `[K,C,R,S]=[2,1,3,3]`, output shape `[N,K,P,Q]=[1,2,3,3]`을 뜻한다.
- **stride와 padding:** `stride`는 kernel이 input 위를 한 번에 이동하는 칸 수이고, `padding`은 input 가장자리에 덧붙이는 0의 칸 수다. 가로·세로에 같은 값을 쓰는 이 예제에서는 `P=floor((H+2·padding-R)/stride)+1`, `Q=floor((W+2·padding-S)/stride)+1`이며, `stride=1`, `padding=0`을 넣으면 `P=Q=3`이다. 여기서 `floor(x)`는 계산 결과 `x`의 소수점 이하를 버리는 함수다.
- **기호 구분:** 이 예제의 `N`은 batch 크기이므로 에너지 식 `N_l`의 경계별 접근 횟수와 다르다. shape의 `W`는 input width이지만 loop nest의 `W[k,c,r,s]`는 weight tensor 이름이므로 문맥으로 구분해야 한다.
- **loop nest 의사코드 읽기:** `for n,k,p,q`는 모든 output 원소를 하나씩 선택하는 바깥 반복문이고, `for c,r,s`는 선택한 output 원소에 필요한 모든 input channel과 kernel 위치를 순회하는 안쪽 반복문이다. 공통 예제의 실제 범위는 `n=0`, `k=0..1`, `p=0..2`, `q=0..2`, `c=0`, `r=0..2`, `s=0..2`다. `for n,k,p,q`는 네 값이 동시에 한 번만 실행된다는 뜻이 아니라 네 겹의 반복문을 짧게 쓴 것이다.
- **`p+r`, `q+s`의 의미:** `(p,q)`는 현재 만들 output 위치이고 `(r,s)`는 kernel 내부 위치다. 따라서 `I[n,c,p+r,q+s]`는 kernel을 output 위치 `(p,q)`에 놓았을 때 weight `W[k,c,r,s]`와 겹치는 input 값을 선택한다. 예를 들어 `(p,q)=(0,0)`이면 input의 행·열 `0..2`를 읽고, `(0,1)`이면 열이 한 칸 오른쪽으로 이동해 행 `0..2`, 열 `1..3`을 읽는다. `(2,2)`이면 행·열 `2..4`를 읽는다.
- **input 범위를 벗어나지 않는 이유:** `p,q`는 input 크기까지 반복하는 좌표가 아니라, kernel 전체가 input 안에 들어가는 **유효한 output 위치**까지만 반복한다. 공통 예제에서는 `p=0..P-1=0..2`, `r=0..R-1=0..2`이므로 가장 큰 행 좌표도 `p+r=2+2=4`다. `5×5` input의 유효한 행·열 인덱스가 `0..4`이므로 범위를 벗어나지 않는다. 열도 `q+s=2+2=4`로 같다. 잘못해서 `p`를 `0..4`까지 반복하면 지적한 것처럼 최대 `p+r=4+2=6`이 되어 input을 벗어난다. 그래서 output 크기 `P,Q`가 kernel·stride·padding을 고려해 미리 정해진다.
- **좌표 그림으로 이해하기:** `p,q`는 `3×3` 창의 왼쪽 위 시작 위치이고, `r,s`는 그 창 안에서 몇 칸 내려가고 오른쪽으로 갈지를 나타낸다. `5×5` input의 좌표를 다음처럼 놓을 수 있다.

    ```text
           열 q →   0    1    2    3    4
    행 p ↓ 0       i00  i01  i02  i03  i04
           1       i10  i11  i12  i13  i14
           2       i20  i21  i22  i23  i24
           3       i30  i31  i32  i33  i34
           4       i40  i41  i42  i43  i44

    output (p,q)=(0,0) → [i00 i01 i02; i10 i11 i12; i20 i21 i22]
    output (p,q)=(0,1) → [i01 i02 i03; i11 i12 i13; i21 i22 i23]
    output (p,q)=(2,2) → [i22 i23 i24; i32 i33 i34; i42 i43 i44]
    ```

    예를 들어 output 위치가 `(p,q)=(0,1)`이고 kernel 내부 위치가 `(r,s)=(2,1)`이면 input 좌표는 `(p+r,q+s)=(0+2,1+1)=(2,2)`다. 따라서 `W[k,c,2,1]`과 `I[n,c,2,2]`를 곱한다.
- **output 한 칸의 계산:** `(n,k,p,q)=(0,0,0,0)`일 때 `psum`을 0으로 만든 뒤 `r,s=0..2`의 아홉 조합에 대해 `W[0,0,r,s]×I[0,0,r,s]`를 더한다. 아홉 항의 합이 첫 output 원소 `O[0,0,0,0]`이 된다. 그다음 `(p,q)=(0,1)`로 이동하면 psum을 다시 0으로 만들고 `W[0,0,r,s]×I[0,0,r,1+s]`를 합산한다.
- **성립 조건:** 본문 의사코드의 `p+r`, `q+s`는 `stride=1`, `padding=0`인 공통 예제를 단순화한 표현이다. 일반적인 stride와 padding을 반영하면 input 좌표는 `p×stride+r-padding`, `q×stride+s-padding`이 된다. padding 영역을 가리킬 때는 실제 배열 밖을 직접 읽는 것이 아니라 0으로 처리하거나 미리 padding한 input을 사용해야 한다.
- **weight당 9회인 이유:** 공통 예제의 output은 output channel마다 `P×Q=3×3=9`개 위치를 가진다. 하나의 고정된 weight `W[k,c,r,s]`는 자신의 output channel `k`에 있는 9개 output 위치 `(p,q)`를 계산할 때 각각 한 번씩 사용되므로 총 `N×P×Q=1×3×3=9회` 사용된다. 전체로도 `162 logical uses ÷ 18 unique weights = 9회/weight`다. 일반적인 표에서는 값별 사용 횟수가 다를 수 있어 평균이라고 표현하지만, 이 예제는 모든 weight가 똑같이 9회 사용되므로 **평균 9회이자 각 weight가 정확히 9회**다.
- **질문 기록:** 2026-08-04 — “CONV와 GEMM의 정의는?”
- **질문 기록:** 2026-08-06 — “공통 CONV 예제에서 왜 weight당 9개 출력 위치에 사용되어 평균 9회가 되는가?”
- **질문 기록:** 2026-08-06 — “공통 CONV 예제의 `N`, `C`, `K` 등 모든 기호는 무엇을 뜻하는가?”
- **질문 기록:** 2026-08-11 — “`for n,k,p,q`와 `for c,r,s`로 작성된 CONV 의사코드는 어떻게 실행되는가?”
- **질문 기록:** 2026-08-12 — “`for n,k,p,q`, `psum`, `W[k,c,r,s]×I[n,c,p+r,q+s]`로 작성된 수식이 여전히 이해되지 않아 좌표 그림으로 다시 설명해 달라.”
- **질문 기록:** 2026-08-12 — “`I[n,c,p+r,q+s]`에서 `p+r`, `q+s`가 각각 최댓값이면 input 범위를 벗어나지 않는가?”

## Weight tensor `W[k,c,r,s]`

- **정식 명칭:** Convolution weight tensor 또는 filter/kernel tensor
- **한국어 의미:** 합성곱에서 input feature map의 값을 얼마나 강하게 반영할지 학습한 가중치들의 다차원 배열
- **쉬운 설명:** `W` 전체는 모든 weight를 모은 tensor이고, 대괄호 안의 `k,c,r,s`는 그중 숫자 하나를 고르는 주소다. 즉 `W[k,c,r,s]`는 filter 전체가 아니라 **weight 한 개**다.
- **인덱스 의미:** `k`는 만들 output channel, `c`는 읽을 input channel, `r`과 `s`는 kernel 내부의 세로·가로 위치다. 따라서 shape는 `[K,C,R,S]`이고 원소 수는 `K×C×R×S`다. 이 순서를 흔히 `OIHW`(Output channel, Input channel, Height, Width)라고 부르지만, 프레임워크에 따라 `[R,S,C,K]`처럼 저장 순서가 달라질 수 있다.
- **feature map과의 관계:** input feature map은 `I[n,c,h,w]`, output feature map은 `O[n,k,p,q]`로 나타낸다. stride 1과 padding 0인 예에서는 `O[n,k,p,q] = Σ_{c,r,s} W[k,c,r,s] × I[n,c,p+r,q+s]`다. 즉 output의 한 칸을 만들기 위해 input window의 값들과 대응하는 weight를 곱하고 모두 더한다. 고정된 `k`에 속한 `[C,R,S]` weight 묶음 하나가 output feature map의 channel `k` 하나를 만든다.
- **공통 예제:** `[K,C,R,S]=[2,1,3,3]`이므로 filter는 2개이고, filter마다 `1×3×3=9`개 weight가 있어 총 18개다. 두 filter는 같은 `5×5` input feature map을 각각 훑어 `3×3` output channel을 하나씩 만들므로 output shape는 `[N,K,P,Q]=[1,2,3,3]`이다.
- **weight 하나를 추적한 재사용 예:** 첫 번째 filter의 왼쪽 위 weight `W[0,0,0,0]` 하나만 보자. 이 값은 첫 번째 output channel의 `(p,q)=(0,0)`부터 `(2,2)`까지 총 `3×3=9`개 output 위치를 계산할 때 한 번씩 쓰인다. `DRAM: 재사용 없음` baseline에서는 이 weight를 사용할 때마다 DRAM에서 아홉 번 읽는다. `온칩: 재사용 실현`에서는 처음 한 번만 DRAM에서 읽고 SRAM이나 RF에 보관한 뒤, 나머지 여덟 번은 온칩에서 다시 사용한다. 나머지 17개 weight도 같은 방식으로 각각 아홉 번 쓰인다.
- **`18 weights × 9 positions`를 읽는 순서:** 서로 다른 weight는 `filter 2개 × filter당 3×3개 = 18개`다. output channel 하나의 공간 위치는 `3×3=9곳`이고, 각 weight는 이 9곳에서 한 번씩 사용된다. DRAM 경계에서 재사용하지 않는 baseline은 사용할 때마다 다시 읽으므로 `18개 × weight당 9회 = 162회 read`가 된다. 같은 계산을 output 기준으로 보면 `output 18개 × output당 weight 9개 = 162회 read`로도 셀 수 있다.
- **output도 18개인데 왜 계산이 18회가 아닌가:** output 원소 하나는 weight 하나와 대응하지 않는다. output 한 칸은 자기 output channel을 담당하는 `3×3=9개` weight와 input window의 9개 값을 각각 곱한 뒤 더해서 만든다. 첫 번째 filter의 weight 9개는 첫 번째 output channel의 9칸을 만들어 `9칸×9 MAC=81 MAC`, 두 번째 filter도 다른 weight 9개로 두 번째 output channel의 9칸을 만들어 `81 MAC`을 수행한다. 따라서 전체는 `81+81=162 MAC`이다. 첫 번째 filter의 weight가 두 번째 output channel 계산에 쓰이는 것은 아니다.
- **weight 수와 output 수가 모두 18인 이유:** 이 예제에서 weight 수는 `K×C×R×S=2×1×3×3=18`, output 수는 `N×K×P×Q=1×2×3×3=18`이다. 두 수가 같은 것은 이 예제에서 우연히 `C×R×S=9`와 `N×P×Q=9`가 같기 때문이며, 일반적인 CONV에서 weight 수와 output 수가 항상 같다는 뜻은 아니다.
- **전체 횟수와 byte:** 서로 다른 weight는 18개지만 MAC에 투입되는 논리적 사용 횟수는 `18×9=162회`다. 재사용이 없으면 DRAM read도 162회여서 `162×2B=324B`이고, 온칩 재사용을 실현하면 DRAM read는 고유 weight마다 한 번인 18회여서 `18×2B=36B`다. 따라서 weight의 DRAM traffic은 `324B/36B=9×` 감소한다.
- **`324B`가 뜻하는 것:** `16-bit = 2B`이므로 `162회 × 2B/read = 324B`다. 이는 324B의 서로 다른 weight를 저장한다는 뜻이 아니라, 실제 저장 용량이 36B인 같은 weight 묶음을 아홉 번 옮긴 **누적 DRAM traffic**이다. DRAM 안에 weight 복사본 9세트가 있다는 뜻도 아니다.
- **줄지 않는 것과 새로 산정할 것:** 두 경우 모두 같은 output을 만들기 때문에 전체 MAC 수 162와 weight의 논리적 사용 162회는 줄지 않는다. 줄어드는 것은 DRAM 경계를 넘는 횟수뿐이다. 온칩 재사용에서도 SRAM·NoC·RF를 거쳐 MAC에 weight를 공급하는 비용은 남으므로, 전체 에너지는 그 비용을 별도로 더해야 한다.
- **이상적 하한이라는 조건:** `36B`는 18개 weight를 한 번씩만 DRAM에서 가져와 필요한 동안 온칩에 유지할 수 있다는 이상적 하한이다. 실제 하드웨어에서는 온칩 용량 부족에 따른 재로드, DRAM burst 크기, 정렬, cache-line 단위 전송 때문에 DRAM traffic이 36B보다 커질 수 있다.
- **주의:** weight tensor는 학습되는 filter 값이고 feature map은 layer를 통과하며 생기는 activation 데이터이므로 서로 다른 tensor다. weight가 input feature map에 적용되어 output feature map을 만든다는 연산 관계가 있다.
- **문서 맥락:** `04_npu-memory-hierarchy-data-reuse.md`의 [데이터 재사용과 데이터플로우 Taxonomy](04_npu-memory-hierarchy-data-reuse.md#2-데이터-재사용과-데이터플로우-taxonomy-wsosrsnlr)에 있는 `W[k,c,r,s] × I[n,c,p+r,q+s]` 식과 [공통 CONV 트래픽 예제](04_npu-memory-hierarchy-data-reuse.md#공통-conv-트래픽-예제)의 shape를 연결해 해석한다.
- **질문 기록:** 2026-08-06 — “왜 weight를 `W[k,c,r,s]`로 표현하며 feature map과는 무슨 관계인가?”
- **질문 기록:** 2026-08-11 — “18개 weight가 9개 출력 위치에서 쓰일 때 DRAM 재사용 없음과 온칩 재사용은 무엇을 뜻하는가?”
- **질문 기록:** 2026-08-14 — “`DRAM: 재사용 없음: 18 weights × 9 positions = 162개의 16-bit weight read = 324B` 계산을 설명해 달라.”
- **질문 기록:** 2026-08-14 — “output shape도 18개이고 weight도 18개인데 162회 계산이 맞는가?”

## 정수 정밀도 (INT16, INT32)

- **정식 명칭:** 16-bit Integer, 32-bit Integer
- **한국어 의미:** 16-bit 정수형, 32-bit 정수형
- **쉬운 설명:** `INT16`과 `INT32`는 정수를 저장할 때 사용하는 bit 수를 나타낸다. bit 수가 많을수록 한 값이 차지하는 공간은 커지지만 표현할 수 있는 정수 범위도 넓어진다.
- **단위 해석:** `bit`는 0 또는 1 한 자리이고, `B`는 byte다. `1B=8bit`이므로 `INT16` 원소 하나는 `16bit=2B`, `INT32` 원소 하나는 `32bit=4B`다.
- **문서 맥락:** 공통 CONV 예제는 input과 weight를 `INT16(2B)`, 최종 output을 `INT32(4B)`로 둔다. input은 `25개×2B=50B`, weight는 `18개×2B=36B`, output은 `18개×4B=72B`다. 더 넓은 output 자료형은 여러 곱셈 결과를 누적한 값을 담는 예제 조건이며, 모든 NPU가 항상 이 정밀도 조합을 사용한다는 뜻은 아니다. 자세한 계산은 `04_npu-memory-hierarchy-data-reuse.md`의 [공통 CONV 트래픽 예제](04_npu-memory-hierarchy-data-reuse.md#공통-conv-트래픽-예제)를 참조한다.
- **질문 기록:** 2026-08-06 — “`input/weight=INT16(2B)`, `output=INT32(4B)`를 포함한 예제의 모든 표기는 무엇을 뜻하는가?”

## GEMM

- **정식 명칭:** General Matrix-Matrix Multiplication
- **한국어 의미:** 일반 행렬-행렬 곱
- **쉬운 설명:** 두 행렬 `A`와 `B`를 곱해 새 행렬 `C=A×B`를 만드는 연산이다. `C`의 각 값은 `A`의 한 행과 `B`의 한 열에 있는 값들을 서로 곱해 더한 결과다.
- **문서 맥락:** convolution과 신경망의 여러 연산을 GEMM 형태로 바꾸어 NPU의 MAC 배열에서 실행할 수 있다. tiling은 큰 행렬을 RF와 SRAM에 맞는 작은 조각으로 나누어 같은 데이터를 재사용하게 한다.
- **질문 기록:** 2026-08-04 — “CONV와 GEMM의 정의는?”

## Feature map

- **정식 명칭:** Feature map
- **한국어 의미:** CNN layer가 입력으로 받거나 출력으로 만드는 공간 형태의 activation 데이터
- **쉬운 설명:** 이미지처럼 높이와 너비를 가진 값들을 channel별로 모아 놓은 지도다. 앞쪽 layer에서는 선·모서리 같은 단순한 반응을, 뒤쪽 layer에서는 더 복잡한 패턴에 대한 반응을 담을 수 있다.
- **문서 맥락:** `feature map`은 layer의 입력과 출력을 모두 가리킬 수 있는 일반 용어다. 현재 layer로 들어오면 `ifmap`, 그 layer가 계산해 내보내면 output feature map이라고 구분한다. 각 칸에 저장된 개별 수치나 그 수치들의 tensor를 강조할 때는 `activation`이라고 부른다.
- **질문 기록:** 2026-08-04 — “ifmap와 feature map도 선수 지식에 추가해 줘.”

## ifmap

- **정식 명칭:** Input Feature Map
- **한국어 의미:** 현재 CNN layer에 입력되는 feature map
- **쉬운 설명:** convolution filter가 훑으면서 계산할 입력 데이터다. 첫 layer에서는 원본 이미지나 전처리된 이미지에 가깝고, 두 번째 이후 layer에서는 보통 바로 앞 layer가 만든 feature map을 입력으로 받는다.
- **weight와의 차이:** ifmap은 현재 입력에 따라 달라지는 데이터이고, weight는 학습을 통해 정해진 filter 값이다. CONV에서는 filter의 weight와 ifmap의 대응 위치를 곱하고 더해 output feature map을 만든다.
- **공통 예제:** `I[n,c,h,w]`가 ifmap이며 shape는 `[N,C,H,W]=[1,1,5,5]`다. 즉 batch 1개, input channel 1개, 높이·너비 `5×5`이므로 총 25개의 INT16 값, 즉 `25×2B=50B`다. `3×3` filter는 이 ifmap 위에서 한 칸씩 이동하며, output 한 칸을 계산할 때마다 ifmap의 `3×3=9개` 값과 weight 9개를 대응시켜 사용한다.
- **layer 사이 관계:** 첫 번째 layer가 만든 output feature map은 다음 layer 입장에서 ifmap이 된다. 따라서 ifmap은 데이터 자체의 영구적인 이름이 아니라 **현재 어느 layer를 기준으로 보느냐**에 따라 붙는 역할 이름이다.
- **문서 맥락:** `input`은 현재 보고 있는 layer를 기준으로 정해진다. 따라서 같은 feature map도 앞 layer에서는 출력이지만 다음 layer에서는 ifmap이 될 수 있다. `04_npu-memory-hierarchy-data-reuse.md`의 [공통 CONV 트래픽 예제](04_npu-memory-hierarchy-data-reuse.md#공통-conv-트래픽-예제)에서 `I`가 ifmap에 해당한다.
- **질문 기록:** 2026-08-04 — “ifmap와 feature map도 선수 지식에 추가해 줘.”
- **질문 기록:** 2026-08-14 — “ifmap은 무엇인가?”

## Tiling

- **정식 명칭·별칭:** Tiling, loop tiling, blocking
- **한국어 의미:** 큰 데이터와 연산 범위를 작은 조각으로 나누는 기법
- **쉬운 설명:** 전체 tensor나 행렬이 가까운 메모리에 들어가지 않을 때, RF나 SRAM에 들어갈 크기의 tile로 나누어 하나씩 계산하는 방법이다. 책상에 큰 퍼즐 전체를 올릴 수 없어서 작은 구역씩 꺼내 작업하되, 꺼낸 조각은 책상 위에서 최대한 여러 번 사용하는 것과 비슷하다.
- **작은 예:** `4×4` 행렬을 `2×2` tile로 나누면 각 행렬은 네 조각이 된다. 왼쪽 위 출력 tile은 `C00=A00×B00+A01×B10`으로 계산하며, `C00` psum을 온칩에 둔 채 필요한 `A`·`B` tile을 바꾸어 누적한다. 전체 `64 MAC`은 그대로이고 DRAM 재읽기를 줄이는 것이 목적이다.
- **주의할 점:** tile이 너무 작으면 reload와 제어 횟수가 늘고, 너무 크면 SRAM/RF를 넘어서 psum spill이 생길 수 있다. CONV에서는 인접 tile의 halo가 겹칠 수 있고, 행렬 크기가 tile 크기의 배수가 아니면 가장자리에서 PE 활용률이 낮아질 수 있다.
- **문서 맥락:** tile을 RF나 SRAM에 머물게 하면 그 안의 데이터를 여러 번 재사용해 DRAM traffic을 줄일 수 있다. 자세한 개념과 그림은 `04_npu-memory-hierarchy-data-reuse.md`의 [Tiling이란? — 큰 연산을 온칩에 맞게 나누기](04_npu-memory-hierarchy-data-reuse.md#tiling이란--큰-연산을-온칩에-맞게-나누기), 정량 계산은 [64×64 GEMM의 tiling 전후](04_npu-memory-hierarchy-data-reuse.md#계산-예제--6464-gemm의-tiling-전후)를 참조한다.
- **질문 기록:** 2026-08-04 — “tiling·fusion·sparsity·PIM의 정의는?”
- **질문 기록:** 2026-08-12 — “tiling이 많이 나오는데 무엇이며, 웹 이미지를 포함한 별도 설명 섹션을 추가해 달라.”

## Fusion

- **한국어 의미:** 여러 연산이나 layer를 결합하여 실행하는 기법
- **쉬운 설명:** 앞 연산이 만든 중간 결과를 DRAM에 저장했다가 다음 연산이 다시 읽지 않고, 온칩 SRAM이나 데이터 전달 경로를 통해 바로 이어서 사용하는 방법이다.
- **문서 맥락:** intermediate activation의 DRAM write와 read를 줄일 수 있지만, 여러 layer의 데이터를 동시에 보관해야 하므로 SRAM 용량과 데이터 수명이 늘 수 있다. convolution tile의 겹치는 가장자리인 halo도 함께 처리해야 한다. 자세한 설명은 `04_npu-memory-hierarchy-data-reuse.md`의 [producer intermediate 원리](04_npu-memory-hierarchy-data-reuse.md#producer-intermediate-원리)를 참조한다.
- **질문 기록:** 2026-08-04 — “tiling·fusion·sparsity·PIM의 정의는?”

## Sparsity

- **한국어 의미:** 0이거나 생략 가능한 값이 많은 성질
- **쉬운 설명:** weight나 activation에 0이 많으면 그 값을 저장하거나 옮기거나 곱하는 일을 건너뛸 수 있다. 이런 0이 많은 정도를 sparsity라고 한다.
- **문서 맥락:** 실제 이득을 얻으려면 0이 아닌 값의 위치를 나타내는 metadata, 압축 해제, 불규칙한 접근, PE별 작업량 불균형 비용까지 함께 계산해야 한다. 같은 유효값을 반복해서 쓰는 reuse와는 다른 개념이다. 자세한 설명은 `04_npu-memory-hierarchy-data-reuse.md`의 [재사용과 희소성 구분](04_npu-memory-hierarchy-data-reuse.md#재사용과-희소성-구분)을 참조한다.
- **질문 기록:** 2026-08-04 — “tiling·fusion·sparsity·PIM의 정의는?”

## 상각 (Amortization)

- **정식 명칭·표현:** Amortization, amortize
- **한국어 의미:** 한 번 드는 초기 비용을 여러 번의 사용이나 실행에 나누어 평균 비용으로 계산하는 것
- **쉬운 설명:** 처음에 큰 배송비를 한 번 내고 가져온 재료를 여러 요리에 계속 쓰면, 요리 한 번당 배송비는 작아진다. 배송비 자체가 사라진 것은 아니지만 여러 요리에 나누어 부담하는 것이다.
- **식:** 초기 비용이 `C`, 반복 횟수가 `R`이면 실행 한 번당 평균 초기 비용은 `C/R`이다. 예를 들어 weight를 처음 배치하는 데 `1,000B`를 옮기고 GEMV를 100번 실행하면, weight 최초 배치 traffic의 실행당 평균은 `1,000B/100=10B`다.
- **PIM 문서 맥락:** weight `W`를 PIM memory로 최초 load하거나 갱신하는 비용은 실제로 존재한다. 그러나 같은 `W`로 GEMV를 여러 번 수행하면 그 최초 비용을 여러 실행에 상각할 수 있어 steady state의 실행당 host-boundary weight traffic이 작아진다. 반대로 `W`가 자주 바뀌어 한두 번만 사용된다면 충분히 상각되지 않아 PIM의 이득이 줄어든다.
- **주의:** 상각은 총비용을 삭제하거나 공짜로 만드는 것이 아니다. **총비용은 한 번 지불하되 비교 단위를 실행당 평균으로 바꾸는 것**이다. 비용을 다른 효과가 메워 없애는 `상쇄`와도 뜻이 다르다.
- **문서 위치:** `04_npu-memory-hierarchy-data-reuse.md`의 [PIM 경계 회계](04_npu-memory-hierarchy-data-reuse.md#pim-경계-회계)에서 최초 weight load 비용을 반복 GEMV에 나누는 조건을 설명할 때 사용한다.
- **질문 기록:** 2026-08-14 — “상각한다는 것은 무슨 뜻인가?”

## PIM

- **정식 명칭:** Processing-in-Memory
- **한국어 의미:** 메모리 내부 또는 가까이에서 수행하는 연산
- **쉬운 설명:** 큰 데이터를 멀리 있는 연산기로 계속 옮기는 대신, 계산 회로나 기능을 메모리 내부 또는 근처에 배치하여 데이터가 이동하는 거리를 줄이는 구조다.
- **DRAM 중심의 세 분류:** Processing Near Memory(PNM)는 shared global bus 뒤의 memory 가까운 별도 logic에서, digital PIM은 sense amplifier가 만든 0/1을 사용하는 bank 주변부에서, analog PIM은 sense amplifier 전의 cell 전하·bitline 전압 같은 신호로 계산한다. 이 분류는 DRAM 기준이며 SRAM·ReRAM에는 같은 경계가 그대로 적용되지 않을 수 있다.
- **PNM의 장단점:** 기존 memory와 통합하기 상대적으로 쉽고 host 왕복을 줄일 수 있지만, bank에서 PNM 연산기까지의 내부 이동과 module·interface·software 연결 비용은 남는다.
- **Digital PIM의 장단점:** bank의 병렬 bandwidth와 안정적인 digital 값을 함께 활용할 수 있지만, 연산기와 buffer가 memory die의 면적·전력·열을 사용하고 지원하지 않는 연산은 host로 보내야 한다.
- **Analog PIM의 장단점:** cell·bitline에서 대규모 병렬 연산을 수행하여 이동과 에너지를 크게 줄일 잠재력이 있지만, noise·공정 편차·제한된 precision과 ADC·DAC 변환 비용 때문에 정확도와 구현 난도가 높다.
- **핵심 trade-off:** 연산기가 cell에 가까워질수록 데이터 이동을 줄일 잠재력은 커지지만, 아직 안정적인 0/1이 아닌 신호를 다뤄야 하므로 정확도 관리와 회로 구현은 더 어려워진다.
- **문서 맥락:** PIM은 선택한 host-facing 경계의 weight 이동을 줄일 수 있지만, memory 내부 read, input 배포, psum reduction, 변환과 동기화는 여전히 필요하다. 따라서 모든 데이터 이동을 없애는 기술로 이해하면 안 된다. 자세한 설명은 `04_npu-memory-hierarchy-data-reuse.md`의 [PIM 경계 회계](04_npu-memory-hierarchy-data-reuse.md#pim-경계-회계)를 참조한다.
- **질문 기록:** 2026-08-04 — “tiling·fusion·sparsity·PIM의 정의는?”
- **질문 기록:** 2026-08-13 — “6장 PIM을 지정한 블로그의 내용과 그림을 바탕으로 더 쉽게 다시 작성해 달라.”
- **질문 기록:** 2026-08-13 — “PIM 절에서 PNM·Digital PIM·Analog PIM 각각의 장단점은 왜 따로 설명되어 있지 않은가?”

## 폰 노이만 구조 (Von Neumann architecture)

- **정식 명칭:** Von Neumann architecture 또는 stored-program computer architecture
- **한국어 의미:** 명령어와 계산할 데이터를 memory에 저장해 두고, processor가 이를 가져와 순서대로 실행하는 컴퓨터 구조
- **이름의 유래:** John von Neumann(존 폰 노이만)의 이름을 딴 용어다. 1945년 von Neumann 명의의 EDVAC 보고서 초안이 stored-program 구조를 널리 알리는 데 큰 영향을 주어 이 이름이 붙었다. 다만 실제 개념과 컴퓨터 개발에는 여러 연구자가 함께 기여했으므로, 폰 노이만 한 사람이 현대 컴퓨터를 혼자 발명했다는 뜻은 아니다.
- **쉬운 설명:** DRAM은 재료 창고이고 CPU·GPU·NPU는 요리사라고 생각하면 된다. 요리사는 계산할 때마다 창고에서 input과 weight를 가져오고, 계산한 결과를 다시 창고로 보낸다. 창고와 요리사 사이의 통로가 좁으면 요리사가 아무리 빨라도 재료가 도착할 때까지 기다리게 된다.
- **왜 PIM 그림을 폰 노이만 구조라고 부르는가:** `04_npu-memory-hierarchy-data-reuse.md` 6장의 왼쪽 그림은 memory cell이 있는 DRAM과 logic unit이 있는 CPU/GPU가 분리되어 있고, 그 사이의 외부 경로로 데이터가 왕복하는 모습을 보여 준다. 이는 전통적인 폰 노이만 계열 시스템에서 나타나는 **연산기-memory 분리와 데이터 이동 병목**을 강조한다. PIM은 일부 연산기를 memory 쪽에 두어 이 왕복을 줄이므로 반대쪽 비교 대상으로 쓰였다.
- **왜 당시 이 구조를 선택했는가:** 폰 노이만이 memory 병목을 만들려고 선택한 것이 아니다. 당시 ENIAC 같은 초기 컴퓨터는 새로운 문제를 풀 때 plugboard의 전선을 다시 연결하거나 switch를 다시 설정하는 작업이 필요했다. 프로그램 명령어를 숫자처럼 memory에 저장하면 배선을 바꾸지 않고 다른 프로그램을 불러올 수 있어, 한 기계를 여러 문제에 사용하는 **범용성**과 자동 실행 능력이 크게 좋아졌다.
- **중앙 연산기와 하나의 memory를 둔 이유:** 1940년대에는 진공관 logic이 크고 비싸며 고장에도 민감했다. 모든 memory cell 옆에 연산기를 복제하기보다 중앙 arithmetic unit과 control unit을 두는 편이 구현 가능성이 높았다. EDVAC 보고서도 범용 기계를 위해 중앙 control이 효율적이라고 보았고, 명령어·중간 결과·수치 자료에 필요한 memory를 가능한 한 하나의 교환 가능한 memory 조직으로 다루면 구조와 동기화를 단순화할 수 있다고 설명했다.
- **당시 얻은 것과 나중에 생긴 대가:** 얻은 것은 `프로그램 교체가 쉬운 범용 컴퓨터`였고, 대가는 instruction과 data가 중앙 연산기와 memory 사이의 제한된 통로를 공유한다는 점이었다. 초기에는 이 구조의 단순성과 범용성이 훨씬 중요했다. 이후 processor 계산 속도가 memory 전달 속도보다 빠르게 증가하면서 통로에서 기다리는 시간이 커졌고, 이것이 오늘날 강조하는 폰 노이만 병목이다. 즉 **병목을 선택한 것이 아니라 좋은 초기 trade-off의 약점이 시대가 지나며 커진 것**이다.
- **왜 처음부터 PIM으로 만들지 않았는가:** 당시 memory는 delay line 같은 저장 장치였고, 지금처럼 작은 memory cell 주변에 대량의 digital MAC이나 analog 연산기를 집적할 반도체 공정이 없었다. 1940년대 진공관으로 memory 전체에 연산기를 분산하는 것은 크기·비용·전력·신뢰성 면에서 현실적이지 않았다. PIM은 고집적 반도체와 AI의 대규모 data movement가 등장한 뒤 이 오래된 trade-off를 다시 조정하는 접근이다.
- **그림의 한계:** 엄밀한 폰 노이만 구조의 핵심에는 **명령어와 데이터가 같은 memory와 경로를 공유하는 stored-program 방식**이 포함된다. 그러나 6장의 그림은 명령어 fetch, control unit, cache 계층을 생략하고 weight 이동만 보여 준다. 따라서 “폰 노이만 구조 전체”라기보다 **폰 노이만 병목을 설명하기 위한 단순화 그림**으로 읽는 것이 정확하다. 현대 CPU·GPU도 cache와 여러 전용 경로를 사용하므로 그림처럼 항상 DRAM을 매 연산마다 직접 읽는 것은 아니다.
- **작은 예:** `y=Σᵢwᵢxᵢ`에서 INT8 weight 4개와 INT8 input 4개로 `4 MAC`을 수행하고 INT32 결과 하나를 저장한다고 하자. 값이 cache에 없다는 단순 조건에서는 memory→compute로 `weight 4B + input 4B`, compute→memory로 `result 4B`, 합계 `12B`가 경계를 지난다. 이상적 PIM에서 weight가 memory 쪽에 이미 상주하면 host 경계에는 `input 4B + result 4B = 8B`만 보일 수 있지만, weight 4B의 memory 내부 read 자체가 사라지는 것은 아니다.
- **문서 맥락:** `04_npu-memory-hierarchy-data-reuse.md`의 [그림으로 먼저 이해하기 — PIM은 무엇을 줄이는가](04_npu-memory-hierarchy-data-reuse.md#그림으로-먼저-이해하기--pim은-무엇을-줄이는가)에서 기존 구조와 PIM의 데이터 이동 경로를 비교할 때 사용된다.
- **근거 자료:** [von Neumann, First Draft of a Report on the EDVAC (1945)](https://fab.cba.mit.edu/classes/862.22/notes/computation/vonNeumann-1945.pdf)의 중앙 arithmetic/control, 공용 memory 조직과 stored instruction 설명 및 [Computer History Museum의 stored-program 역사](https://www.computerhistory.org/revolution/story/87)를 참고했다.
- **질문 기록:** 2026-08-13 — “PIM 절의 그림에 나오는 폰 노이만 구조는 무엇이며, 왜 저 구조를 폰 노이만 구조라고 부르는가?”
- **질문 기록:** 2026-08-13 — “폰 노이만은 왜 연산기와 memory가 분리된 저 구조를 채택했는가?”
