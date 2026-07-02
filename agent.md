# AI Agent 행동(Action) 의사결정 예측 챌린지 - AI Agent Collaborative Guide

## 1. 대회 개요 및 목표 (Competition Overview & Goal)
- **대회명**: 2026 AI·SW중심대학 디지털 경진대회 : AI부문 (DACON)
- **핵심 목표**: AI 코딩 에이전트 세션의 특정 시점에 기록된 상태 데이터를 바탕으로, **에이전트가 다음에 수행할 행동(Action)을 14개 클래스 중 하나로 예측**하는 경량·고속 의사결정 AI 모델 설계 및 구현.
- **배경**: 복잡한 생성이나 장문 추론 이전 단계에서, 제한된 연산 자원 및 짧은 지연 시간 내에 에이전트의 주요 탐색·수정·실행·대화 행동 분기 및 의도를 판단.

---

## 2. 데이터 구성 및 예측 대상
- **입력 피처 구성**:
  1. `current_prompt`: 현재 사용자 발화 텍스트
  2. `history`: 직전까지의 대화 및 행동 이력 (멀티턴 텍스트/시퀀스)
  3. `session_meta`: 요금제, 잔여 토큰 예산, 작업공간 상태(`open_files`, `last_ci_status`, `git_dirty`) 등 세션 메타정보 (정형 데이터)
- **예측 타겟**: 총 **14개 행동(Action) 클래스** (`apply_patch`, `ask_user`, `edit_file`, `glob_pattern`, `grep_search`, `lint_or_typecheck`, `list_directory`, `plan_task`, `read_file`, `respond_only`, `run_bash`, `run_tests`, `web_search`, `write_file`).

---

## 3. 평가 지표 (Evaluation Metric)
- **공식 평가 지표**: **Macro-F1 Score** (14개 클래스에 대한 Macro-averaged F1)
  \[
  \text{Macro-F1} = \frac{1}{N} \sum_{i=1}^{N} F1_i \quad (N=14)
  \]
- **전략적 함의**: 특정 다수 클래스에 편향된 예측을 방지하고 소수 불균형 클래스(`web_search`, `lint_or_typecheck`, `list_directory` 등)에 대한 성능 보장이 최종 스코어에 결정적으로 작용함.

---

## 4. 제출 및 시스템 제약 조건 (Constraints & Environment)
- **제출 형식**: `submit.zip` (추론 코드 `script.py` + 모델 가중치 `model/` + 의존성 `requirements.txt`)
- **서버 환경**: Ubuntu 22.04.5, NVIDIA T4 (16GB VRAM), 3 vCPU, 12GB RAM, **인터넷 차단 오프라인 환경**
- **실행 시간 제한**: 패키지 설치 ≤ 10분, 추론 실행 ≤ 10분
- **용량 제한**: `submit.zip` ≤ 1GB

---

## 5. 협업 및 반복 실험 체계 (Collaborative Experimentation Protocol)

이후 프로젝트를 이어받는 모든 AI 에이전트 및 팀원은 아래의 **실험 규약 및 2-Trial 전략**을 철저히 준수하여 협업합니다.

### 5.1. 2-Trial 전략 (Two-Trial Strategy)
- **Trial 1 (현재 진행 중, Iter 1 ~ Iter 10)**: 
  - **전통적 기계학습(Traditional ML) & 피처 엔지니어링 집중**.
  - LightGBM, CatBoost 등 경량 트리 모델과 정형/비정형(TF-IDF, SVD, 정규식 카운트) 피처의 조합으로 10분 이내 초고속 추론 및 1GB 이하 압축 조건을 완벽 충족하며 Macro-F1 한계까지 극대화.
- **Trial 2 (Trial 1 한계 도달 시 계획)**:
  - 데스크탑 고성능 환경(NVIDIA RTX 5090)을 활용한 **Deep Learning / sLLM(DeBERTa-v3, RoBERTa 등 경량 인코더 파인튜닝)** 파이프라인 도입.

### 5.2. 실험 디렉토리 격리 규격 (`experiments/exp-*`)
- 각 Iteration마다 시도한 코드는 반드시 독립된 폴더(`experiments/exp-01/`, `experiments/exp-02/`, ...)에 분리하여 저장합니다.
- **모델 가중치 미보존 원칙**: 코드 및 난수 시드(Seed)가 고정되어 완벽히 재현 가능하므로, 디스크 공간 절약을 위해 각 `exp-*` 폴더 내에 학습된 모델(`.pkl` 등)은 보존하지 않고 실험 스크립트(`run_exp.py`)만 관리합니다.

### 5.3. 실험 로그 지식 저장소 (`EXPERIMENT_TRACKER.md`)
- **필수 의무**: 다음 실험을 설계할 때, 새로운 에이전트는 **반드시 최상위 폴더의 `EXPERIMENT_TRACKER.md`를 먼저 판독**해야 합니다.
- 해당 지식 베이스에는 각 실험 ID별 가설, 적용 기법, Macro-F1 스코어 변화량, 취약 클래스 분석, 그리고 **기법 채택 여부(Adopt/Reject)** 가 상세히 기록되어 있어 중복 시도를 방지하고 성과가 검증된 피처만 누적합니다.

---

## 6. Trial 1 진행 현황 요약 (Summary of Iterations)

| Iteration | 폴더명 | 시도 내용 | Macro-F1 | vs Baseline | 상태 |
|---|---|---|---|---|---|
| **Iter 1** | `exp-01` | `current_prompt` 단일 텍스트 + TF-IDF(25K) + LogReg | **0.4205** | Baseline | ✅ 완료 |
| **Iter 2** | `exp-02` | `history` 최근 4턴 발화 및 직전 액션 태그 결합 | **0.5200** | +0.0995 | ✅ 완료 |
| **Iter 3** | `exp-03` | `session_meta` 정형 피처 + 텍스트 LightGBM 하이브리드 | **0.5602** | +0.1397 | ✅ 완료 |
| **Iter 4** | `exp-04` | 전체 행동 궤적 시퀀스(`[ACT_HIST]`) 및 CI 실패 상호작용 피처 | **0.5936** | +0.1731 | ✅ 완료 |
| **Iter 5** | `exp-05` | 13개 핵심 액션별 도메인 특화 키워드 정규식(Regex) 카운트 | **0.5940** | +0.1735 | ✅ 완료 |
| **Iter 6** | `exp-06` | LightGBM 서브샘플링(`colsample=0.6`) 및 최소 리프 튜닝 | **0.5946** | +0.1741 | ✅ 완료 |
| **Iter 7** | `exp-07` | Word(1~2 N-gram) + Character-WB(3~5 N-gram) 하이브리드 TF-IDF | **0.6025** | +0.1820 | ✅ 완료 |
| **Iter 8** | `exp-08` | 이종 선형 모델 (SGDClassifier Log Loss) 상호보완성 탐색 | **0.5368** | Standalone | ✅ 완료 |
| **Iter 9** | `exp-09` | 소수 클래스 확률 임계값 최적화 (SciPy Powell Multipliers) | **0.6188** | +0.1983 | ✅ 완료 |
| **Iter 10** | `exp-10` | Trial 1 상위 모델 OOF Weighted Soft-Voting 및 최종 제출 패키징 | 예정 | - | ⏳ 대기 |

---

## 7. CUDA-Only Parallel Experiment Protocol (2026-07-03)
- Current CUDA branch: `codex/cuda-only-iter-20260703`.
- Next 5 iterations must be CUDA-first deep-learning experiments. Do not spend iterations on CPU-bound primary models such as LogisticRegression, TF-IDF-only classifiers, CPU LightGBM, or CPU CatBoost.
- Use PyTorch/Transformers training loops with tensors and model weights on `cuda:0`, AMP enabled, and explicit CUDA availability checks. CPU work is allowed only for data loading, JSON parsing, tokenization, and metric aggregation.
- Parallel experiment numbering must use a collision-resistant prefix. For this branch, reserve `cuda25-001` through `cuda25-005` and write experiment code/results under `experiments/cuda25-*/`.
- Other machines should reserve a different prefix or numeric block before writing files, for example `cuda26-001` or `cuda25-101`, to avoid branch merge conflicts.
- Each experiment should keep its own `config.json`, `run_exp.py`, and `metrics.json` inside its prefixed directory. Prefix-scoped shared code may live under a directory such as `experiments/cuda25-common/`; shared edits outside the reserved prefix should be avoided unless they are project-wide utilities agreed in advance.
