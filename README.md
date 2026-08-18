# NPU Seminars

NPU(Neural Processing Unit) 아키텍처를 주제로 한 세미나 자료 저장소입니다.

## 챕터 목록

### Chapter 4. NPU 메모리 계층과 데이터 재사용

온칩 메모리(SRAM)와 오프칩 메모리(DRAM/HBM) 간의 대역폭 한계를 극복하기 위한 NPU의 메모리 관리 전략을 다룹니다.

- **주요 내용**
  - 메모리 계층 구조와 설계 원리 (RF · SRAM · DRAM/HBM + NoC)
  - 데이터 재사용과 데이터플로우 Taxonomy (WS · OS · RS · NLR)
  - Systolic Array와 Roofline Model을 이용한 병목 분석
  - PIM, Fused-Layer, Sparse/Compression 등 CNN 가속 심화 기법
  - Transformer/LLM 워크로드 (prefill · decode · attention · KV cache)
- **자료**
  - 학습 문서: [04_npu-memory-hierarchy-data-reuse.md](04_npu-memory-hierarchy-data-reuse/04_npu-memory-hierarchy-data-reuse.md)
  - 학습 용어 사전: [GLOSSARY.md](04_npu-memory-hierarchy-data-reuse/GLOSSARY.md)
  - 발표 자료(PPT): [Google Slides](https://docs.google.com/presentation/d/1vniejIiOIhwtS-zWanjpQ-ue90QBByn_/edit?usp=drive_link&ouid=114775802549443164481&rtpof=true&sd=true)
