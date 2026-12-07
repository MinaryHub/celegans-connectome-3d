# *C. elegans* Connectome 3D

예쁜 꼬마선충(*Caenorhabditis elegans*) 자웅동체(Hermaphrodite)의 전체 신경망(뉴런 302개, 체벽 근육 95개, 화학 시냅스 3,638개, 갭 정션 1,080개, 신경근접합부 926개)을 공개 데이터로부터 디지털화(ETL)하고 3D WebGL로 가시화·시뮬레이션하는 웹 애플리케이션입니다.

- **라이브 데모 (GitHub Pages)**: https://minaryhub.github.io/celegans-connectome-3d/

## 데이터 출처 및 디지털화 파이프라인

- **원천 데이터 (`data/raw/`)** — OpenWorm 공식 저장소:
  - `herm_full_edgelist.csv`: 자웅동체 전체 화학/전기 시냅스 엣지 리스트 (`openworm/CElegansNeuroML`)
  - `owmeta_cache.json`: 302개 뉴런 및 95개 체벽 근육 메타데이터(역할·신경전달물질·수용체) (`openworm/c302`)
  - `c302_C_Full.net.nml`: VirtualWorm 기반 3D 체세포 좌표(µm) (`openworm/c302`)
- **표준 산출물**:
  - `public/data/connectome.json`: 3D 뷰어·시뮬레이터용 정규화 JSON
  - `data/processed/connectome.graphml`: NetworkX / Gephi / Cytoscape 호환 표준 GraphML

## 시뮬레이션 모델

- *C. elegans* 뉴런의 생리학적 특성인 **연속 등급 전위(Graded-Potential)** + **적응 피드백(Adaptation)** 동역학 모델.
- **수용체 기반 정밀 시냅스 극성 (Receptor-Aware Polarity)**: 시냅스전 신경전달물질과 시냅스후 수용체 발현(`owmeta_cache.json`)을 매칭하여 654개 화학 시냅스의 극성을 정밀 분기(GluCl `AVR-14/15`, `GLC-3`, ACh `LGC-46/GAR-2`, 5-HT `MOD-1/SER-4`, DA `DOP-2/3/LGC-53`, TA `LGC-55/SER-2`, 흥분성 GABA `EXP-1`). UI 토글로 기존 GABA-only 단순 모델과 실시간 비교 가능.
- **갭 정션(Gap Junction)**: 양방향 전기적 확산 전도 $g(V_j - V_i)$.
- **근육 수축 연동 3D 체형 굽힘(Body Undulation)**: 95개 체벽 근육 활성도를 24-체절 등/배 수축 차이로 집계·적분하여 선충 체형 윤곽과 뉴런/시냅스 전체를 실시간 굽힘 변형하며, 좌측 패널에 24-체절 등/배 파동 히트맵을 표시.
- **행동 회로 프리셋 6종**: 전방 촉각 회피, 후방 촉각 전진, 유해 자극 회피, 화학주성, 인두 펌핑, 전진 유영·근육 파동.
- **최단 시냅스 경로 탐색 & 멀티 오실로스코프**: 두 뉴런 간 가중 Dijkstra 최단 경로를 3D 씬에 금빛 오버레이로 강조하고, 경로상 뉴런들의 막전위 파형을 단일 시간축에 겹쳐 전파 지연을 실시간 비교.
- **302×302 2D 인접 행렬 뷰**: 해부학적 역할 블록 × 전후축 정렬 기반 인접 행렬과 실시간 발화 오버레이(셀 클릭 시 3D 최단 경로·자극 연동).

## 실행 및 검증 명령

```bash
# 1. 커넥톰 데이터 디지털화(ETL) 및 정합성 검증
npm run data:build

# 2. 시뮬레이터 · 경로 탐색기 단위 테스트
node scripts/test_simulator.ts
node scripts/test_pathfinder.ts

# 3. 개발 서버 실행 (http://127.0.0.1:5173)
npm run dev

# 4. 타입 체크 및 프로덕션 빌드
npm run build
```
