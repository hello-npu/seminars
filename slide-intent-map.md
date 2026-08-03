# Slide Intent Map

| # | Slide job / audience question | Main sentence | Source IDs | Visible details | Notes carry | Visual problem / failure |
|---:|---|---|---|---|---|---|
| 1 | peak와 전체 실행시간을 왜 나누나 | 빠른 행렬 연산기만으로 모델 전체 속도를 보장할 수 없다 | F-001, D-006 | 물류와 AI의 별도 두 행, 부품+경로→전체 결과 | 비유의 비일대일 대응 | 두 비유가 하나의 직렬 pipeline으로 합쳐지면 실패 |
| 2 | 비교 전에 어떤 비용 구조를 알아야 하나 | 계산·이동·지원 조건은 서로 다른 세 전제다 | C-002, E-002 | 반복 계산/I/O, 이동 비용, 지원 조건을 완전한 문장으로 표시 | MAC 상세 | 독립 전제를 인과 화살표로 잇거나 여백을 위해 축약하면 실패 |
| 3 | 공통 기능이 많은데 무엇을 비교하나 | 기능 유무보다 실행 순서와 데이터 위치의 계획 범위를 비교한다 | C-001, E-001, E-002 | GPU/NPU 동일 깊이, 공통 기반, fusion·tiling 주석 | 물류 비유 종료 | 작은 외부 그림이나 대각 화살표가 주장을 대신하면 실패 |
| 4 | 사양 상한이 실제 성능으로 어떻게 바뀌나 | 공급 지연과 경로 밖 비용을 거쳐 서비스 지표가 나온다 | C-002 | 3개 주 단계, 2개 경고 지점, TTFT/TPOT 주석 | 개별 stack 예시 | `손실 1/2` 같은 임시 명사나 독립 카드로 보이면 실패 |
| 5 | GPU와 NPU를 실제로 어떻게 비교하나 | 사양→동일 조건 모델 측정→배포 검증 순서로 비교한다 | E-003 | 각 단계의 조건·답·한계, TOPS 주석 | round details | 연구 분류표나 승패 ranking처럼 보이면 실패 |
| 6 | GPU가 새 연산과 행렬곱을 어떻게 실행하나 | 코드 선택·작업 배정·데이터 공급이 이어져야 전용 연산기가 일한다 | C-001, E-001 | 4단계 행위 문장, memory supply 라벨, kernel/warp/SM/Tensor Core 주석 | Hopper 세대 차이 | scheduler를 data mover로 그리거나 용어만 나열하면 실패 |
| 7 | compile과 runtime의 차이는 무엇인가 | 양쪽 모두 두 단계를 쓰지만 결정의 배분 비중이 다르다 | C-003, E-006 | compile/runtime 정의, 4개 결정 질문, 미리/실행 중 구분 | SDK 변화 | dynamic/static 이분법 또는 기능 목록 표가 되면 실패 |
| 8 | 공정한 비교를 위해 무엇을 고정하나 | 같은 Transformer 선형층과 입력 조건을 맡기고 실행 방법만 비교한다 | C-003 | 변수 정의, shape/precision/batch 고정, GEMM 주석, 다음 장 질문 | 선형대수 상세 | 식만 크게 보이거나 비교 이유가 notes에만 있으면 실패 |
| 9 | 같은 행렬곱의 속도는 어디서 갈리나 | 분할·배치·공급 방식이 연산기 대기와 이용률을 바꾼다 | C-003, E-001, E-002, D-001, D-002 | 두 lane의 공통 질문, 한국어 행위 문장, 완전한 인과 문장, 경계·용어 주석 | 세대별 물리 경로 | 20개 용어 목록이나 특정 RBLN floorplan처럼 보이면 실패 |
| 10 | Llama block에서 행렬곱 사이를 무엇이 잇나 | attention·cache·residual·gated MLP가 하나의 block 경로를 만든다 | C-004, E-004, D-003 | phase header, 두 residual, cache read/write, 3개 용어 주석 | serving engine 물리 fusion | 작은 약어와 교차선 때문에 5초 안에 경로를 못 찾으면 실패 |
| 11 | 같은 graph의 support 경계는 무엇을 바꾸나 | 같은 operator graph 위에 자원·memory·support 관점을 추가한다 | C-004, E-004, E-006, D-004 | SAME/NEW bridge, graph 외부 3개 callout, 분리된 AOT/eager 사례 | 실제 SDK placement | 모든 node를 이중 mapping하거나 automatic fallback으로 일반화하면 실패 |
| 12 | ecosystem은 어떻게 비교하나 | 존재보다 coverage·constraint·maturity를 비교한다 | C-005, E-005 | equal-depth five layers | product list 축약 | feature scoreboard면 실패 |
| 13 | benchmark 전에 무엇을 고정하나 | model 이름보다 workload contract가 먼저다 | C-006, E-003, E-007, D-005 | evolution, five axes, TTFT/TPOT | public-result boundary | model ranking이면 실패 |
| 14 | 언제 NPU를 검토하나 | 조건은 측정 이유를 만들 뿐 우위를 증명하지 않는다 | C-006, C-007, D-006 | four-stage funnel ending measurement | Q&A prompt | NPU 선택 CTA면 실패 |
