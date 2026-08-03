# Research Source Inventory

전체 54개 출처와 claim 연결은 `01-sources/source-map.md`와 `02-research/claims-table.md`가 canonical record다. 이 문서는 deck production에서 직접 사용할 핵심 source와 evidence boundary를 추린 inventory다. 확인일은 2026-07-14이다.

| Source | Type / Status | Slides | Use / Locator | Evidence Boundary | Audience Label |
|---|---|---:|---|---|---|
| S01 CUDA Programming Guide | NVIDIA official / Verified | 3, 6, 9 | SIMT, warp, SM, memory model | CUDA representative, not all GPU ISA | NVIDIA CUDA |
| S03 TensorRT optimization | NVIDIA official / Verified | 3-6, 10, 12 | fusion and DRAM materialization | supported pattern only | NVIDIA TensorRT |
| S06 Cloud TPU architecture | Google official / Verified | 3, 9-11 | MXU, vector, scalar, HBM flow | TPU case, not universal NPU | Google Cloud TPU |
| S08 Eyeriss | Original paper / Verified | 2, 4, 9, 14 | local reuse and movement cost | CNN accelerator, not LLM floorplan | Eyeriss, ISCA 2016 |
| S09 Roofline | Original report / Verified | 5 | peak vs bandwidth bound | conceptual bound, no product result | Roofline model |
| S10-S11 MLPerf docs/results | Benchmark owner / Verified | 5, 13-14 | scenario, accuracy, power boundary | compare only matched conditions | MLCommons |
| S12 ONNX Runtime EP | Official project / Verified | 11 | graph allocation/fallback example | provider-specific behavior | ONNX Runtime |
| S15-S17 NVIDIA operation stack | NVIDIA/HF official / Verified | 12 | operator, serving, model integration | breadth, not universal compatibility | NVIDIA official docs |
| S18-S21 Neuron/XLA | Official / Verified | 12 | non-NVIDIA framework bridges | cross-check only | AWS/PyTorch docs |
| S22-S24 AMD/Gaudi operation | Official / Verified | 12, Q&A | alternative software/K8s paths | Q&A and anti-generalization | AMD/Intel docs |
| S25-S32 RBLN software stack | Rebellions official / Verified | 7, 9, 12 | compiler/runtime/serving/operator/metrics | version and model coverage vary | RBLN SDK docs |
| S33 ATOM architecture | Vendor whitepaper / Verified with caveat | 9, 11 | command/task, scratchpad, TDMA/HDMA | ATOM-specific; all rights reserved; redraw | Rebellions ATOM |
| S34 ATOM MLPerf v3 summary | Vendor summary / Conditional | Q&A only | historical ResNet/BERT case | not current LLM or general win | RBLN/MLPerf v3 |
| S37 Ampere architecture | NVIDIA official / Verified | 5 | precision/sparsity TOPS conditions | definition example, no product contest | NVIDIA Ampere |
| S38-S41 MLPerf LLM methodology/data | Benchmark owner / Verified | 5, 13 | TTFT, TPOT, throughput, concurrency | round-specific; S40 no RBLN as of access date | MLCommons Inference |
| S42 REBEL-Quad brochure | Vendor claim only | Q&A only | Llama 3.3 internal measurement | not independent evidence | Rebellions vendor claim |
| S43-S47 RBLN support/compiler docs | Rebellions official / Verified | 7, 11-13 | supported families, shape constraints, AOT/eager behavior | SDK/version/path-specific | RBLN SDK docs |
| S48-S50 MLPerf modern/agentic | Benchmark owner / Verified | 13 | reasoning, MoE, speculative, agentic workload | v6.1 methodology has no result yet | MLCommons v6.x |
| S51 Meta Llama 3 `model.py` | Official implementation / Verified | 10-11 | `Attention`, `FeedForward`, `TransformerBlock` | Llama 3 family; redraw, do not copy code | Meta Llama 3 |
| S52 Llama 3 Herd paper | Original paper / Verified | 10-11 | architecture context and GQA | support source, not execution benchmark | Meta Llama 3 paper |
| S53 Hopper architecture | NVIDIA official / Verified | 6, 9 | Fig. 3, 4, 15; HBM/L2/SM/Tensor Core | Hopper example, no vendor performance claim | NVIDIA Hopper |
| S54 CUTLASS Efficient GEMM | NVIDIA official / Verified | 9 | hierarchical tile, warp GEMM, epilogue | representative kernel path | NVIDIA CUTLASS |

## User-Provided Facts

- 지난 발표의 주제와 범위
- NPU Lab의 역할은 model 가능성 검토와 교육
- 발표 시간 25+5분, 청중 수준, 후속 발표 세 주제
- RBLN이 project anchor이며 exact device generation은 미정

## Synthesis / Not Direct Hardware Fact

- `hardware potential → software realization → service value`는 다수 근거를 연결한 발표자 synthesis다.
- `대표적인 NPU 실행 구조`는 TPU, ATOM, Eyeriss 기능을 합성한 교육용 시각이다.
- Llama op→NPU functional block 연결은 `대표적인 기능 매핑 예시`이며 product placement가 아니다.
- model fit→stability→efficiency pressure→measurement는 evaluation recommendation이다.

## Not Verified / Excluded From Main Slides

- 최신 GPU와 RBLN NPU의 동일 조건 performance·power multiple
- server NPU의 일반적인 purchase price advantage
- NVIDIA의 모든 public LLM 무수정 optimal execution
- 모든 RBLN unsupported op의 automatic CPU fallback
- vendor REBEL-Quad figure를 independent benchmark로 사용하는 것
- MLPerf v6.0 result 부재를 RBLN performance evidence로 해석하는 것

## Rights And Adaptation Policy

- 핵심 diagram은 여러 1차 자료를 바탕으로 자체 재도식한다.
- Meta code는 복사하지 않고 operator relation만 재구성한다.
- ATOM whitepaper와 Eyeriss figure는 직접 복제하지 않는다.
- Google material은 attribution 가능한 범위를 확인하되 합성 그림은 자체 제작한다.
- full URL, version, access date와 claim mapping은 internal source map에 유지한다.
