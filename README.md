# TCGT-One

TCGT-One fuses Kairos-style temporal provenance modeling with OCR-APT inspired
causal reasoning to deliver a single-branch anomaly detector for CADETS.  The
system ingests per-day provenance graphs, slices them into overlapping windows,
encodes both 5-second temporal buckets and local causal subgraphs, and trains a
DeepSVDD objective to produce window-level anomaly scores with optional
per-node highlights.

## Environment Setup

### Quick Start
```bash
# Run the automated setup script
chmod +x setup_environment.sh
./setup_environment.sh
```

### Manual Installation
```bash
# 1. Create and activate virtual environment (Python 3.12+ required)
python3 -m venv ../venv
source ../venv/bin/activate

# 2. Install PyTorch 2.4.1 for torch.compile compatibility
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121

# 3. Install PyTorch Geometric with exact version matching
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv torch-geometric \
    -f https://data.pyg.org/whl/torch-2.4.0+cu121.html

# 4. Install remaining dependencies
pip install -r requirements-minimal.txt
```

### Requirements Files
- `requirements-tcgt-one.txt`: Complete environment with exact versions
- `requirements-minimal.txt`: Core dependencies with version ranges
- `requirements.txt`: Full freeze of working environment

### Compatibility Notes
- **PyTorch 2.4.1+cu121**: Required for stable torch.compile support
- **Python 3.12+**: Tested and recommended
- **CUDA 12.1**: For GPU acceleration
- **torch_geometric extensions**: Must use `+pt24cu121` wheels for compatibility

## Repository layout

```
project/
  data/
    cadets_day/                # placeholder for parquet inputs
  src/
    io/                        # loading and window construction
    features/                  # normalization + tokenization + encoders
    model/                     # TCB blocks, memory, DeepSVDD heads
    train/                     # losses, metrics, AMP-enabled loop
    eval/                      # inference + summary utilities
  configs/
    cadets.yaml                # reference experiment settings
  run_train.py                 # training entrypoint
  run_eval.py                  # evaluation entrypoint
  run_summarize_graph.py       # per-day graph summarization
```

## Preparing CADETS day graphs

TCGT-One는 **기존 Kairos 전처리 파이프라인**을 그대로 활용하여 일별
프로비넌스 그래프를 생성한 뒤, 해당 그래프를 15분(스트라이드 5분)
서브그래프로 잘라 모델 입력으로 사용합니다.  먼저
``DARPA/CADETS_E3`` 디렉터리의 ``create_database.py``로 CADETS 데이터를
Postgres에 적재하고, 이후 ``kairos_utils.py``와 ``embedding.py``를 재사용하는
추출기를 실행하여 parquet 파일을 얻습니다.  아래 스크립트는 이 과정을 한 번에
수행하여 ``project/data`` 트리 아래에 일별 그래프를 생성합니다.

```bash
python run_prepare_cadets.py \
  --output project/data/cadets_day \
  --days 20180403,20180404,20180405,20180406,20180411,20180412,20180413 \
  --idmap project/data/idmap/global_ids.pkl
```

내부적으로 ``kairos_utils.init_database_connection``을 이용해 ``event_table``을
조회하고, ``embedding.py``의 경로/IP 계층화 함수를 통해 노드 속성을
주석화합니다.  결과 디렉터리에는 ``nodes_YYYYMMDD.parquet`` 및
``edges_YYYYMMDD.parquet`` 쌍과 raw→global ID 매핑(``idmap``)이 저장됩니다.

## Data expectations

Input parquet/arrow files follow the Kairos convention and must provide
``nodes_YYYYMMDD.parquet`` and ``edges_YYYYMMDD.parquet``.  Each node row is
mapped to a global ``int64`` identifier via ``idmap`` while each edge encodes
``src``, ``dst``, ``etype`` and event timestamp ``t``.

* 노드 타입: ``process``, ``pipe``, ``file``, ``flow``
* 엣지 타입: ``execute``, ``unlink``, ``change_principal``,
  ``modify_file_attributes``, ``rename``, ``link``, ``write``, ``read``,
  ``sendto``, ``recvfrom``, ``sendmsg``, ``recvmsg``, ``modify_process``,
  ``connect``, ``mmap``, ``fcntl``, ``fork``, ``truncate``, ``lseek``,
  ``flows_to``, ``accept``, ``create_object``, ``close``, ``exit``, ``open``,
  ``bind``, ``signal``, ``other``

## Dataset splits & ground truth

``configs/cadets.yaml``는 CADETS E3 공개 범위(2018-04-03 07:07:57 ~
2018-04-14 06:35:00 UTC)에 맞춰 정상/공격 데이터를 다음과 같이 나눕니다.

* **학습(정상)**:
  * 2018-04-03, 2018-04-04 전체
  * 2018-04-05 00:00–12:00 (UTC)
  * 2018-04-06 00:00–11:21 (UTC)
  * 2018-04-11 00:00–15:08 (UTC)
  * 2018-04-12 00:00–14:00 (UTC)
  * 2018-04-13 00:00–09:04 (UTC)
* **검증(정상)**: 2018-04-05 12:00 이후 – 임계값/하이퍼파라미터 튜닝용
* **테스트(공격 포함)**: 2018-04-06, 2018-04-11, 2018-04-12, 2018-04-13

공격 구간의 ground truth는 DARPA CADETS 문서에서 제공된 BSD1~BSD4 시간대를
그대로 반영했습니다.

| 구간 | 시작 (UTC)           | 종료 (UTC)           |
|------|----------------------|----------------------|
| BSD1 | 2018-04-06 11:21:00 | 2018-04-06 12:08:00 |
| BSD2 | 2018-04-11 15:08:00 | 2018-04-11 15:15:00 |
| BSD3 | 2018-04-12 14:00:00 | 2018-04-12 14:38:00 |
| BSD4 | 2018-04-13 09:04:00 | 2018-04-13 09:15:00 |

YAML 설정의 ``train_exclude``와 ``val_include``는 위 시간대를 그대로 반영해
학습/검증용 데이터셋이 자동으로 필터링되도록 합니다. ``ground_truth_intervals``는
공격 구간을 ISO 문자열로 저장하고, ``label_min_overlap``은 윈도우가 이상 구간과
최소 60초 이상 겹칠 때 양성으로 간주하도록 정의합니다. ``run_eval.py``는 별도
``--intervals``나 ``--labels`` 인자를 주지 않아도 이 설정을 자동으로 불러와
윈도우별 라벨을 생성하고, AUROC/PR-AUC/EER, BSD 구간별 리콜과 전체 Precision을
출력합니다. 출력 JSON(``scores.json``)에는 각 윈도우에 대한 라벨 맵도 함께
기록됩니다.

## Model overview

* **Temporal branch:** multi-head self-attention over 5-second buckets with
  SwiGLU feed-forward layers.
* **Causal branch:** relational graph attention (GATv2-style) with optional
  edge-type biasing.
* **Gate fusion:** adaptive mixing of temporal and causal summaries followed by
  layer normalization.
* **Memory:** optional bf16 per-node memory (48 dims) updated after each window
  to retain cross-window context.
* **Head:** Soft-boundary DeepSVDD on window embeddings with optional
  node-level auxiliary head, both maintaining EMA centers and EVT thresholds.

## 개선 사항: 연구자 관점에서의 4대 우려 해소

우려되었던 네 가지 포인트(피처 표현력, DeepSVDD 한계, 그래프 단순화,
평가 부재)를 다음과 같이 직접 보완했습니다.

1. **피처 표현력 강화**
   * 랜덤 프로젝션을 제거하고, BPE/해싱 출력 위에 학습 가능한
     `TrainableTextProj`를 도입했습니다.
   * 다중 해시 및 부호 해싱을 적용한 경량 벡터라이저와 경로/명령줄 LRU
     캐시를 추가하여 충돌을 줄이면서도 파라미터 수를 크게 늘리지
     않았습니다.
   * 텍스트 합성기는 기본으로 2층 Tiny Transformer
     (`text_proj_type=transformer`)를 사용해 명령줄/경로의 의미론적 패턴을
     학습하며, 연산 여유가 부족한 경우 `text_proj_type=mlp`나
     `text_proj_type=cnn`으로 낮출 수 있습니다.
   * 노드 피처에는 윈도우 내 **행동 빈도(Action Frequency)**와
     **유휴 기간 통계(Idle Period)**를 추가해 read/write/execute/network
     비율, in/out 방향 비중, 총 이벤트 수, 평균/최대/최소 유휴 간격,
     누적 활성 구간, lifespan 등을 동시에 학습합니다. 모든 값은 캡(cap)을
     둔 Min–Max 스케일링과 L2 정규화를 거쳐 특정 경로/IP에 치우치지 않고
     일반화된 행동 패턴을 학습하도록 구성했습니다.
   * 버킷/노드 입력은 학습형 인코더를 통해 128차원으로 정규화되며,
     자가학습 프리텍스트(MTR, NBP)를 켜면 초반 8epoch 동안 경로/명령줄
     표현을 선행 학습합니다.

2. **DeepSVDD 견고성 개선**
   * Soft-boundary DeepSVDD(`ν=0.03`)와 EVT 기반 임계값 산출을 지원합니다.
   * 학습 루프는 상위 2% 샘플 클리핑, 일 경계별 center 감쇠(`β=0.01`)
     등 오염 허용치와 드리프트 제어를 자동으로 적용합니다.

3. **그래프 단순화 완화**
   * 희귀-유지 샘플링과 타입별 최소 쿼터(기본 1개)를 WindowBuilder에
     통합하여 드문 etype 조합이 잘리지 않도록 했습니다.
   * 드롭 비율/희귀 유지 통계를 버킷 피처와 그래프 통계로 노출하고,
     선택적으로 32차원 스케치 벡터를 추가합니다.

4. **평가 표준화**
   * `run_eval.py`는 윈도우 점수 CSV, 병합된 알람 CSV, EVT/Conformal
     임계, BSD 구간별 리콜/정밀도를 한 번에 산출합니다.
   * `scores.json`에는 임계값과 병합 알람이 포함되어 재현 가능한 로그를
     제공합니다.

5. **리소스 안정성 보완**
   * `KairosWindowDataset`은 일별 윈도우를 온디맨드로 생성·캐싱하여
     대량의 윈도우가 존재해도 초기화 시 메모리를 모두 점유하지 않습니다.
   * `NodeMemory`는 LRU 기반 상한과 일 경계 감쇠를 지원해 장기간 학습 시
     메모리 크기가 선형적으로 증가하지 않습니다.

## Training configuration

The reference ``configs/cadets.yaml`` mirrors the target experiment:

* 15-minute windows with 5-minute stride and 5-second buckets.
* 3 stacked TCB blocks, 4-head attention, SwiGLU FFN (×1.5).
* Soft-boundary DeepSVDD main loss plus temporal consistency, causal smoothness,
  optional node auxiliary and 프리텍스트(MTR/NBP) 손실.
* AdamW (lr=3e-4, wd=1e-4) with 5 epoch warmup into cosine decay, bf16 AMP,
  ``torch.compile`` and checkpointing.
* Target hardware/runtime: 100 epochs in ~4–5h on A100 40GB or RTX 4090.
* Dataset 구성은 ``max_cached_days``로 온디맨드 캐시 크기를, 모델/학습 설정은
  ``memory_max_nodes``와 ``train.memory_decay``로 노드 메모리 상한과 감쇠율을
  조정할 수 있습니다.
* 텍스트 인코더는 ``text_proj_type``(transformer 기본, mlp/cnn 옵션)과
  ``text_proj_chunk``로 제어할 수 있어, 데이터 특성에 맞춰 표현력과 비용을
  선택합니다.

## Usage

Train on the specified days:

```bash
python run_train.py --config configs/cadets.yaml
```

필요하면 ``--days`` 인자로 다른 정상일을 직접 지정할 수 있습니다.

Evaluate on attack days and emit scores:

```bash
python run_eval.py --config configs/cadets.yaml --checkpoint checkpoints/epoch_099.pt \
  --output cadets_scores.json --metadata
```

`--metadata`를 지정하면 WindowBuilder가 각 윈도우의 노드 메타데이터와
버킷별 대표 이벤트를 함께 수집합니다.  평가 결과는 다음 세 가지 파일로
저장되어 이후 요약 그래프나 LLM 기반 리포트 작성에 활용할 수 있습니다.

1. `cadets_scores.json`: 윈도우 점수, 임계값, 자동 생성된 윈도우 라벨,
   병합 알람 목록.
2. `cadets_scores.context.json`: 각 이상 윈도우에 대한 노드 메타데이터,
   버킷 이벤트 요약, 노드 점수와 타입.
3. `cadets_scores.windows.csv` / `cadets_scores.alarms.csv`: 수치 로그.

Summarize a day into contextual anomaly subgraphs:

```bash
python run_summarize_graph.py --config configs/cadets.yaml --day 20180406 \
  --scores cadets_scores.json --topk_nodes 0.05 --seed_per_type 3 \
  --max_edges 64 --output summary.json
```

요약기는 연구에서 제시된 절차에 맞춰 다음 단계를 수행합니다.

1. 노드 타입별로 이상 점수가 높은 시드 노드 ``n_seed``개를 선정합니다.
2. 각 시드를 중심으로 1-홉 양방향 탐색을 수행하고, 시드 대비 점수가
   충분하거나 고득점 엣지로 연결된 이웃만 남기도록 가지치기합니다.
3. 서브그래프가 ``max_edges``를 초과하면 Louvain 커뮤니티(가능 시) 또는
   가중치 기준 슬라이스로 분할하여 분석 가능한 크기를 유지합니다.
4. 포함된 노드 점수를 합산해 서브그래프 점수를 부여하고, 임계값 이하인
   결과는 자동으로 필터링합니다.

출력에는 각 서브그래프의 핵심 노드/엣지 정보뿐 아니라 윈도우별 버킷
이벤트 요약과 경로·명령줄 메타데이터가 포함되어 LLM 기반 위협 보고서에
즉시 활용할 수 있습니다.

## Testing

Smoke tests can be executed with small synthetic parquet files to validate that
loading, windowing and model forward passes operate without raising errors.