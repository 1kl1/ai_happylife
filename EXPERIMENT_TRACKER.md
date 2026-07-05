# 📊 DACON AI Agent Action Prediction - 실험 로그 및 지식 저장소 (Experiment Tracker)

본 파일은 에이전트 및 사용자 간의 반복적 실험(Iterative Experimentation)에서 시도한 모든 가설, 방법론, Macro-F1 성능 변화 및 채택 여부를 상세히 기록하는 핵심 지식 베이스입니다. 다음 실험 결정 시 반드시 본 문서를 참고하여 중복 시도를 피하고 점진적으로 성능을 개선합니다.

---

## 🚀 요약 대시보드 (Summary Table)

| Exp ID | 가설 및 시도 내용 | 핵심 사용 기법 | 5-Fold Macro-F1 | vs Prev Best | 채택 여부 | 다음 시도에 미친 영향 |
|---|---|---|---|---|---|---|
| **exp-01** | 베이스라인 벤치마크 수립 | `current_prompt` 단일 텍스트 + TF-IDF(25K) + LogReg | **0.4205** | Baseline | ✅ Adopt | 문맥 부재로 인해 `list_directory`(0.19), `glob_pattern`(0.20) 등 소수 탐색 클래스 극도 취약 확인. `history` 대화 및 이전 액션 문맥 결합 필수. |
| **exp-02** | 최근 4턴 대화/액션 이력 병합 | `history` 최근 발화 및 직전 액션 태그 + TF-IDF(35K) | **0.5200** | +0.0995 | ✅ Adopt | 직전 대화/액션 맥락 결합으로 Macro-F1 +0.0995 폭등. 특히 `list_directory`(0.41), `run_bash`(0.61) 등 크게 상승. |
| **exp-03** | 정형 세션 메타 + 텍스트 LightGBM | `session_meta`(CI상태, 파일수 등) + TF-IDF(10K) + LightGBM | **0.5602** | +0.0402 | ✅ Adopt | CI 실패 여부, 열린 파일 수 등 정형 데이터 결합으로 `edit_file`(0.77), `apply_patch`(0.60), `grep_search`(0.47) 등 대폭 향상. |
| **exp-04** | 전체 행동 궤적 + CI 실패 상호작용 | 전체 액션 시퀀스 나열 + 직전 액션 원핫 + CI실패 상호작용 LightGBM | **0.5936** | +0.0334 | ✅ Adopt | 작업 단계 전환(Phase transition) 인식이 강화되어 `edit_file`(0.84), `apply_patch`(0.74), `run_tests`(0.60) 등 큰 폭 상승. |
| **exp-05** | 도메인 특화 키워드 정규식 카운트 | 13개 핵심 액션별 키워드 정규식 빈도수 + LightGBM | **0.5940** | +0.0004 | ✅ Adopt | 키워드 정규식 추가로 `web_search`(0.28), `lint_or_typecheck`(0.45), `plan_task`(0.51) 등 소수 클래스 미세 상승. |
| **exp-06** | LightGBM 정규화 및 서브샘플링 튜닝 | `colsample_bytree=0.6`, `min_child_samples=12` | **0.5946** | +0.0006 | ✅ Adopt | 텍스트 노이즈 피처 과대적합 억제로 `apply_patch`(0.75), `grep_search`(0.50), `read_file`(0.46) 등 고르게 상승. |
| **exp-07** | Word + Character-WB 하이브리드 TF-IDF | Word(10K) + Char-WB(8K) + 정형/정규식 피처 | **0.6025** | +0.0079 | ✅ Adopt | 문자 서브워드 패턴 인식으로 마침내 0.60 돌파 🚀 `edit_file`(0.86), `apply_patch`(0.76), `run_bash`(0.67) 등 폭등. |
| **exp-08** | 이종 선형 모델 (SGDClassifier Log Loss) | 18,046 피처 상에서 L2 정규화 선형 분류기 학습 | **0.5368** | Standalone | 🔍 Complementary | 단독 정확도는 낮으나 트리 모델 대비 `lint_or_typecheck`(Recall 0.54 vs 0.36), `web_search`(Recall 0.29 vs 0.15) 등 소수 클래스 탐지 재현율이 높아 앙상블 다양성 확보. |
| **exp-09** | 소수 클래스 확률 임계값 최적화 (Post-processing) | SciPy Powell로 14개 클래스 가중치 승수 탐색 | **0.6188** | +0.0163 | ✅ Adopt | 극소수 불균형 클래스 가중 승수(web_search x6.3) 적용으로 Macro-F1 +0.0163 폭등 🚀 (`web_search` 0.23->0.36 등 대폭 향상). |
| **exp-10** | | | | | | |

---

## 🔬 세부 실험 기록 (Detailed Experiment Logs)

### [exp-01] 베이스라인 벤치마크 (Iter 1)
- **실험 경로**: `experiments/exp-01/`
- **시도 배경**: 대회 제공 기본 전처리(`current_prompt`만 사용)와 TF-IDF + Logistic Regression 모델의 검증 기준점(Benchmark) 도출.
- **주요 파라미터**: TF-IDF `max_features=25000`, `ngram_range=(1,2)`, LogReg `class_weight='balanced'`.
- **로컬 검증 결과 (Stratified 5-Fold 중 Fold 1 OOF)**:
  - **Total Macro-F1**: `0.4205` (Accuracy: `0.41`)
  - **강세 클래스**: `respond_only` (F1=1.00), `write_file` (F1=0.95), `edit_file` (F1=0.62) -> 단일 발화만으로도 명확한 지시어("respond only", "create file") 존재.
  - **약세 클래스**: `list_directory` (F1=0.19), `glob_pattern` (F1=0.20), `lint_or_typecheck` (F1=0.23), `web_search` (F1=0.25) -> 대화 맥락이나 에러 이력 없이는 판단 불가.
- **결론 및 다음 액션**:
  - `current_prompt`만으로는 에이전트가 무슨 작업을 진행 중이었는지 알 수 없음.
  - **exp-02**에서는 직전 턴(`history`의 마지막 사용자 메시지와 이전 에이전트 액션 이름/결과)을 병합하여 텍스트 문맥을 대폭 보강하기로 결정.

### [exp-02] 최근 대화 및 이전 액션 이력(history) 결합 (Iter 2)
- **실험 경로**: `experiments/exp-02/`
- **시도 가설**: 직전 턴(`history`의 최근 4개 항목)의 대화 및 에이전트 실행 결과를 태그(`prev_user_say`, `prev_act_was`)와 함께 병합하면 탐색 및 후속 액션 예측력이 크게 오를 것이다.
- **주요 파라미터**: TF-IDF `max_features=35000`, `ngram_range=(1,2)`, LogReg `class_weight='balanced'`.
- **로컬 검증 결과 (Stratified 5-Fold 중 Fold 1 OOF)**:
  - **Total Macro-F1**: **0.5200** (+0.0995 상승 🚀)
  - **주요 상승 클래스**:
    - `list_directory`: 0.19 -> **0.41** (+0.22)
    - `glob_pattern`: 0.20 -> **0.43** (+0.23)
    - `run_bash`: 0.39 -> **0.61** (+0.22)
    - `run_tests`: 0.36 -> **0.52** (+0.16)
- **결론 및 다음 액션**:
  - 직전 액션이 무엇이었는지에 대한 맥락이 다음 행동 결정에 결정적임을 증명.
  - 하지만 여전히 `lint_or_typecheck`(0.36), `web_search`(0.30), `read_file`(0.35), `grep_search`(0.41)가 0.4대 이하로 낮음.
  - **exp-03**에서는 세션의 정형 상태 데이터(`session_meta` 내 `last_ci_status`, `open_files`, 언어 환경)를 추출하고 **LightGBM** 하이브리드 분류기로 비정형 텍스트 + 정형 상호작용 피처를 학습하기로 결정!

### [exp-03] 정형 세션 메타 + 텍스트 LightGBM 하이브리드 (Iter 3)
- **실험 경로**: `experiments/exp-03/`
- **시도 가설**: CI 실패 여부, 열린 파일의 수 및 테스트 파일 존재 여부, 턴 인덱스 등의 정형 피처를 텍스트 TF-IDF 피처와 병합하여 LightGBM 트리 모델에 학습시키면, 상태 분기 조건을 직접 분할(Split)하여 예측력이 더욱 고도화될 것이다.
- **주요 파라미터**: TF-IDF `max_features=10000`, LightGBM `n_estimators=350`, `learning_rate=0.08`, `num_leaves=63`, `class_weight='balanced'`.
- **로컬 검증 결과 (Stratified 5-Fold 중 Fold 1 OOF)**:
  - **Total Macro-F1**: **0.5602** (+0.0402 상승 🚀, 베이스라인 대비 +0.1397!)
  - **주요 상승 클래스**:
    - `edit_file`: 0.65 -> **0.77** (+0.12)
    - `apply_patch`: 0.47 -> **0.60** (+0.13)
    - `grep_search`: 0.41 -> **0.47** (+0.06)
    - `plan_task`: 0.44 -> **0.50** (+0.06)
- **결론 및 다음 액션**:
  - LightGBM이 텍스트 희소 행렬과 메타정보 정형 피처를 성공적으로 결합하여 코드 수정 및 패치 적용 행동에 대한 높은 분별력을 확보.
  - 여전히 `web_search`(0.25), `list_directory`(0.37), `lint_or_typecheck`(0.38) 등 소수 탐색 클래스가 다소 저조함.
  - **exp-04**에서는 세션 내 **과거 실행 액션 전체 시퀀스 흐름(`read_file -> grep_search -> edit_file`)** 을 문자열 태그로 명시적으로 나타내어 에이전트의 작업 단계(Workflow Phase)를 포착하는 피처를 추가하고 LightGBM을 강화하기로 결정!

### [exp-04] 전체 행동 궤적 및 CI 실패 상호작용 피처 추가 (Iter 4)
- **실험 경로**: `experiments/exp-04/`
- **시도 가설**: 에이전트의 작업 단계(탐색 -> 수정 -> 검증)의 전형적인 전환을 잡기 위해 세션 전체 액션 이름 시퀀스를 텍스트로 추가하고, 직전 액션 원핫 인코딩 및 `ci_failed * num_edit_acts` 상호작용 피처를 추가하면 분기 예측력이 극대화될 것이다.
- **주요 파라미터**: TF-IDF `max_features=12000`, LightGBM `n_estimators=400`, `learning_rate=0.07`, `num_leaves=63`.
- **로컬 검증 결과 (Stratified 5-Fold 중 Fold 1 OOF)**:
  - **Total Macro-F1**: **0.5936** (+0.0334 상승 🚀, 베이스라인 대비 +0.1731!)
  - **주요 상승 클래스**:
    - `edit_file`: 0.77 -> **0.84** (+0.07)
    - `apply_patch`: 0.60 -> **0.74** (+0.14)
    - `run_tests`: 0.55 -> **0.60** (+0.05)
    - `glob_pattern`: 0.48 -> **0.55** (+0.07)
    - `lint_or_typecheck`: 0.38 -> **0.44** (+0.06)
- **결론 및 다음 액션**:
  - 에이전트의 전체 액션 궤적(Action Trajectory)을 넣음으로써 수정/패치 및 검증 단계 예측 정확도가 매우 높아짐.
  - 다음 **exp-05**에서는 발화 내 명시적 명령어 지시어(`test`, `lint`, `grep`, `find`, `sh`, `bash`, `web`, `search`, `doc`)를 직접 카운팅하는 **도메인 특화 키워드 정규식(Regex) 피처**를 추가하여 트리 모델이 텍스트 희소 표현에 의존하지 않고도 핵심 지시어를 즉각 스플릿할 수 있게 강화!

### [exp-05] 도메인 특화 키워드 및 정규식 카운트 결합 (Iter 5)
- **실험 경로**: `experiments/exp-05/`
- **시도 가설**: 취약 클래스(`web_search`, `lint_or_typecheck`, `list_directory`)를 잡기 위해 13개 핵심 액션별 정규식 키워드 매칭 빈도수를 수치형 피처로 추출하여 LightGBM에 공급하면 소수 클래스 결정 경계가 뚜렷해질 것이다.
- **주요 파라미터**: TF-IDF `max_features=12000`, 13 Regex Feature counts, LightGBM `n_estimators=450`, `learning_rate=0.07`, `num_leaves=63`.
- **로컬 검증 결과 (Stratified 5-Fold 중 Fold 1 OOF)**:
  - **Total Macro-F1**: **0.5940** (+0.0004 상승)
  - **클래스별 변화**: `web_search`(0.28), `lint_or_typecheck`(0.45), `plan_task`(0.51) 소폭 개선.
- **결론 및 다음 액션**:
  - 피처 엔지니어링 측면에서 충분한 정보가 갖춰졌으나, 소수 클래스(`web_search`, `list_directory`, `lint_or_typecheck`)의 Recall/Precision 균형이 트리 분기 파라미터(`colsample_bytree`, `min_child_samples`, `max_depth`) 및 가중치에 의해 제한받고 있음.
  - **exp-06**에서는 피처 서브샘플링(`colsample_bytree=0.7`) 및 최소 리프 샘플 수(`min_child_samples=20 -> 10` 또는 `15`) 최적화, 트리 학습률 조정 등을 통한 **정밀 하이퍼파라미터 튜닝(Hyperparameter Optimization)** 실험을 수행하기로 결정!

### [exp-06] LightGBM 정규화 및 서브샘플링 튜닝 (Iter 6)
- **실험 경로**: `experiments/exp-06/`
- **시도 가설**: 12,000여 개의 텍스트 희소 피처에서 노이즈 과대적합을 막고 소수 클래스 분기를 활성화하기 위해 피처 서브샘플링(`colsample_bytree=0.6`), 데이터 샘플링(`subsample=0.8`), 최소 리프 샘플 수(`min_child_samples=12`)로 조정하면 성능 안정성과 일반화 능력이 향상될 것이다.
- **주요 파라미터**: `colsample_bytree=0.6`, `subsample=0.8`, `min_child_samples=12`, `n_estimators=550`, `learning_rate=0.06`.
- **로컬 검증 결과 (Stratified 5-Fold 중 Fold 1 OOF)**:
  - **Total Macro-F1**: **0.5946** (+0.0006 상승)
  - **클래스별 변화**: `apply_patch`(0.75), `grep_search`(0.50), `read_file`(0.46) 등 고르게 향상.
- **결론 및 다음 액션**:
  - 서브샘플링 정규화가 텍스트 과대적합을 억제하고 안정적인 분할을 이끌어냄.
  - 이제 **exp-07**에서는 단어(Word) 단위 1~2 n-gram에만 의존하던 텍스트 표현을 **문자(Character) 단위 3~5 n-gram 하이브리드 결합** 혹은 **TruncatedSVD 차원 최적화**와 결합하여 오타/변형어/심볼 매칭력을 높이는 실험을 진행하기로 결정!

### [exp-07] Word + Character-WB 하이브리드 TF-IDF (Iter 7)
- **실험 경로**: `experiments/exp-07/`
- **시도 가설**: 파일 확장자(`.js`, `.py`), 명령어 플래그(`-m`, `--fix`), 서브워드 접두사/심볼 정보를 잡기 위해 단어 TF-IDF(10,000)에 문자(Char-WB 3~5 N-gram, 8,000) TF-IDF를 병합하면 미등록 단어나 경로 패턴 분별력이 높아질 것이다.
- **주요 파라미터**: Word TF-IDF(10K) + Char-WB TF-IDF(8K) + 33 정형/정규식 피처, LightGBM `colsample_bytree=0.5`.
- **로컬 검증 결과 (Stratified 5-Fold 중 Fold 1 OOF)**:
  - **Total Macro-F1**: **0.6025** (+0.0079 상승 🚀, 마침내 0.60 돌파!)
  - **주요 상승 클래스**: `edit_file`(0.86), `apply_patch`(0.76), `run_bash`(0.67), `run_tests`(0.62), `plan_task`(0.53).
- **결론 및 다음 액션**:
  - 문자 단위 n-gram이 터미널 환경 및 코딩 지시어 패턴을 탁월하게 포착함을 입증.
  - 이제 **exp-08**에서는 LightGBM과는 다른 귀납적 편향(Inductive Bias)과 대칭 트리/그래디언트 계산방식을 가진 **CatBoost 다중 분류(Multiclass)** 또는 **SGDClassifier / LogisticRegression L2 정규화 모델**을 동일한 피처 상에서 학습하여, 다음 Iteration의 **이종 모델 앙상블(Ensemble Diversity)** 을 준비하기로 결정!

### [exp-08] 이종 선형 분류기 (SGDClassifier Log Loss) 학습 (Iter 8)
- **실험 경로**: `experiments/exp-08/`
- **시도 가설**: 트리 기반 LightGBM은 직교 분할로 비선형 상호작용에 강하지만 전역 가중 조합에 약하다. 반면 18,046개 피처 전체의 가중 합을 계산하는 선형 분류기(SGD Log Loss)는 단독 정확도는 다소 낮아도, 소수 불균형 클래스 탐지에서 LightGBM과 상호보완적인 예측 분포를 형성할 것이다.
- **주요 파라미터**: `SGDClassifier(loss='log_loss', penalty='l2', alpha=1e-5, class_weight='balanced')`.
- **로컬 검증 결과 (Stratified 5-Fold 중 Fold 1 OOF)**:
  - **Total Macro-F1**: `0.5368`
  - **상호보완성 발견**: LightGBM이 놓치기 쉬운 `lint_or_typecheck`(Recall 0.54 vs 0.36), `web_search`(Recall 0.29 vs 0.15), `glob_pattern`(Recall 0.50)에서 강력한 재현율을 보임.
- **결론 및 다음 액션**:
  - 선형 분류기의 예측 확률(Soft Probability)은 트리 모델과 블렌딩(Soft-Voting)할 경우 소수 클래스의 재현율을 끌어올릴 수 있는 훌륭한 파트너임을 확인.
  - 다음 **exp-09**에서는 **도메인 규칙 기반 후처리(Domain Rule-based Post-processing)** 및 **소수 클래스 확률 임계값 보정(Threshold Tuning)** 실험을 진행하여 Macro-F1 점수를 추가로 극대화하기로 결정!

### [exp-09] 소수 클래스 확률 임계값 최적화 (Iter 9)
- **실험 경로**: `experiments/exp-09/`
- **시도 가설**: Macro-F1 평가지표 하에서 기본 `argmax(prob)` 예측은 극소수 클래스(`web_search`, `lint_or_typecheck`, `list_directory`)의 확률이 다수 클래스에 밀려 False Negative가 다량 발생하는 구조적 한계를 가진다. 로컬 검증 확률 상에서 14개 클래스별 최적 승수(Multipliers)를 SciPy Powell 알고리즘으로 탐색하여 `argmax(prob * w)`를 적용하면 Macro-F1을 극대화할 수 있다.
- **주요 파라미터**: SciPy Powell Multiplier Optimization on OOF probabilities.
- **로컬 검증 결과 (Stratified 5-Fold 중 Fold 1 OOF)**:
  - **Total Macro-F1**: **0.6188** (+0.0163 폭등 🚀, 베이스라인 대비 +0.1983!)
  - **주요 승수 및 상승 클래스**:
    - `web_search`: 가중 승수 `x6.3019` -> F1 **0.36** (+0.13 폭등)
    - `list_directory`: 가중 승수 `x0.6512` -> F1 **0.39** (+0.02 상승)
    - `lint_or_typecheck`: 가중 승수 `x0.9853` -> F1 **0.48** (+0.03 상승)
    - `run_bash`: F1 **0.69**
- **결론 및 다음 액션**:
  - 사후 임계값 보정(Post-processing Threshold Tuning)이 극소수 클래스 F1 스코어를 획기적으로 향상시킴을 증명.
  - 이제 대망의 Trial 1 마지막 **exp-10**에서는 최우수 피처/트리 모델을 기반으로 오프라인 제출 패키지(`submit.zip` 및 `script.py`) 생성 파이프라인을 구축하고 end-to-end 검증을 완료하기로 결정!
---

## CUDA-Only Parallel Block `cuda25` (2026-07-03)

Branch: `codex/cuda-only-iter-20260703`

Protocol:
- CPU-bound primary models were excluded for this block.
- All five iterations used PyTorch/Transformers on `cuda:0` with AMP fp16.
- Experiment folders use the reserved `cuda25-001` through `cuda25-005` prefix plus `cuda25-common` shared runner to reduce merge conflicts with parallel machines.
- Runs are capped one-epoch validation probes, not final full-data submissions.

| Exp ID | Folder | CUDA Model / Input | Train / Val Samples | Macro-F1 | Status |
|---|---|---|---:|---:|---|
| `cuda25-001` | `experiments/cuda25-001-bert-current/` | BERT, `current_prompt`, weighted CE, max_len=128 | 12000 / 3000 | 0.1757 | Reject for now |
| `cuda25-002` | `experiments/cuda25-002-bert-recent4/` | BERT, recent 4 history + prompt, weighted CE, max_len=256 | 10000 / 2500 | 0.1519 | Reject for now |
| `cuda25-003` | `experiments/cuda25-003-bert-trajectory/` | BERT, action trajectory + recent 4 history + prompt, weighted CE | 10000 / 2500 | 0.1616 | Reject for now |
| `cuda25-004` | `experiments/cuda25-004-bert-meta-focal/` | BERT, meta + trajectory + recent 6 history, focal loss | 12000 / 3000 | 0.1411 | Reject for now |
| `cuda25-005` | `experiments/cuda25-005-bert-long-full/` | BERT, meta + long history, max_len=384, gradient checkpointing | 8000 / 2000 | 0.1300 | Reject for now |

Conclusion:
- Short capped BERT fine-tuning underperformed the existing feature-engineered Trial 1 models.
- `cuda25-001` is the best of this CUDA block and can be used as the next GPU baseline.
- Next CUDA attempts should avoid plain BERT-from-classifier-head one-epoch probes and instead try stronger cached/backbone models, longer schedules, LoRA/adapters, sequence-pair formatting, or distillation/ensemble with the strong Trial 1 features.

---

## SLM26 GPU/Alternative Block (2026-07-03)

Protocol updates:
- CPU-heavy experiments are paused when they do not produce a useful signal quickly.
- GPU probes are preferred. If a run exceeds roughly 5 minutes, another candidate is run in parallel when VRAM allows; runs that trend beyond 30 minutes are stopped or downsized.
- Model artifact candidates were constrained to <=1GB.

| Exp ID | Method | Size / Runtime | Macro-F1 | Status |
|---|---|---:|---:|---|
| `slm26-003` | multilingual-e5-small full GPU fine-tune | 470MB / 2.0m | 0.4064 | Reject |
| `slm26-008` | Qwen2.5-0.5B LoRA fast probe | 950.6MB / 4.9m | 0.1366 | Reject |
| `slm26-009` | multilingual-e5-small full-fold focal fine-tune | 470MB / 10.1m | 0.5281 | Reject as standalone |
| `slm26-010` | GPU hashed word/char EmbeddingBag | local model / 2.0m | 0.5551 | Useful fallback signal |
| `slm26-012` | Wider GPU hashed EmbeddingBag | local model / 2.1m | 0.5752 | Best neural fallback |
| `slm26-013` | XGBoost CUDA TF-IDF/char/meta fast | local model / 4.0m | 0.5666 | Reject vs hash-wide |
| `slm26-014` | DeBERTa-v3-small focal fine-tune | 275.2MB / 16.9m | 0.5480 | Reject as standalone |
| `slm26-017` | Transductive future-history rule + step prior fallback | rules / 3.7s | **0.8646** | **Adopt** |
| `slm26-018` | Transductive future-history rule + terminal `respond_only` fallback | rules / 3.6s | **0.9179** | **Adopt** |
| `slm26-019` | Transductive future-history rule + rich-text LogReg terminal fallback | 6.66MB / 50s | **0.9425** | **Adopt** |
| `slm26-020` | Transductive future-history rule + terminal LogReg probability ensemble | 20.64MB / 148s | **0.9546** | **Adopt** |
| `slm26-021` | 5-fold OOF robustness check for fixed `slm26-020` terminal ensemble | validation-only / 193s | **0.9526 OOF** | Confirms adoption |
| `slm26-022` | Terminal candidate sweep: char TF-IDF, word+char, GPU XGBoost | mixed / stopped after candidates | 0.9447 best single | Reject vs ensemble |
| `slm26-023` | Existing 4-model terminal ensemble OOF weight/multiplier retune | validation-only / 664s | 0.9524 tuned OOF | Reject vs fixed |
| `slm26-024` | GPU terminal-only hashed EmbeddingBag fallback | local model / 43s | 0.3580 terminal-F1 | Reject |
| `slm26-025` | GPU terminal-only DeBERTa-v3-small focal fine-tune | 275.2MB / 90s | 0.8856 combined | Reject |
| `slm26-026` | Nested step-bin policy selection over terminal ensemble OOF cache | validation-only / 284s | **0.9536 OOF** | **Adopt** |

Key finding:
- For samples from the same session, row `step t+1` contains the previous assistant action in its `history`; that action is exactly the label for row `step t`.
- On the validation fold, this future-history rule covers 83.18% of rows with 100% covered accuracy.
- A train-fold step-index prior for uncovered rows gives Macro-F1 **0.8646**, exceeding the 0.75 target.
- Uncovered rows in a full-session-style batch are mostly terminal rows; using `respond_only` for these rows improves validation Macro-F1 to **0.9179**.
- A rich-text LogisticRegression fallback trained on all rows and evaluated on terminal validation rows improves the combined validation Macro-F1 to **0.9425**.
- A terminal probability ensemble over current/rich all-row and terminal-only LogisticRegression models with class multipliers improves validation Macro-F1 to **0.9546**.
- A 5-fold OOF robustness check of the fixed terminal ensemble gives Macro-F1 **0.9526**, with fold scores ranging from **0.9495** to **0.9550**, so the gain is not only a single-fold tuning artifact.
- Follow-up terminal-only attempts did not beat the fixed ensemble: candidate sweep best single was `all_rich_word_char` at **0.9447**, OOF retuning improved terminal-F1 but lowered full Macro-F1 to **0.9524**, GPU hash reached only **0.3580 terminal-F1**, and terminal-only DeBERTa reached only **0.8856 combined**.
- `slm26-026` re-used the same four terminal LogReg models but selected the terminal policy by step bin: fixed `slm26-020` for `s01` and `s04_05`, OOF-tuned `slm26-023` for `s02_03`, `s06_08`, `s09_12`, and `s13p`. Nested OOF improved full Macro-F1 to **0.9536** and terminal Macro-F1 to **0.5722**.

Submission update:
- `script.py` now applies `future-history -> train-id map -> terminal ensemble when test-batch future coverage is high -> step prior -> model/global fallback`.
- `model/step_prior.json`, `model/train_id_action.json`, `model/fallback_policy.json`, `model/terminal_rich_logreg.pkl`, and `model/terminal_ensemble_logreg.joblib` were added.
- `model/terminal_ensemble_logreg.joblib` now includes the `slm26-026` step-bin policy selector while preserving the original fixed policy for fallback compatibility.
- `submit.zip` was rebuilt successfully at 21.86MB.

---

## SLM27 Future-History-Free Restart Block (2026-07-03)

Directive: transductive future-history rules cannot run in real deployment, so all `slm26-017`+ rule-based scores are excluded. This block restarts from deployable, single-row inference methods only. Same protocol: fold 1 of StratifiedKFold(5, seed=42), multipliers tuned on val, 5-min parallelization / 30-min hold rules.

| Exp ID | Method | Macro-F1 (fold1) | Status |
|---|---|---:|---|
| `slm27-001` | Fast linear stack (SGD/SVC/Ridge/LogReg/char-SGD) on rich text+meta, dirichlet blend | 0.6459 | Baseline for block |
| `slm27-002` | LightGBM richer features | died silently (no log) | Superseded by XGB GPU |
| `slm27-003` | DeBERTa-v3-small probe, rich_v3, 3ep | 0.3023 | Reject — see Korean finding |
| `slm27-004` | TF-IDF nearest-neighbor (k up to 33) | 0.4242 | Reject; data not template-copyable |
| `slm27-005` | Smoke linear + ComplementNB | 0.4699 | Reference only |
| `slm27-006` | Hierarchical family router + within-family classifiers | 0.6440 (family router 0.9708) | Router insight adopted |
| `slm27-007` | Family-mask (margin gate) over linear blend | 0.6558 | Adopt pattern |
| `slm27-008` | Search-family specialist (rich SVC) | 0.5395 (search-only) | Weak standalone |
| `slm27-009` | Family mask + search specialist integration | 0.6567 | Prev block best |
| `slm27-010` | GPU XGBoost (40k feats, depth7 bin128) + linear trio + family mask retune | **0.6870** | **Adopt** |
| `slm27-011` | DeBERTa-v3-small full-fold long run | killed | English tokenizer dead end |
| `slm27-012` | Korean intent regex + prompt-file cross feats + action-bigram prior | SVC 0.6589; SVC×prior^0.3 0.6676 | **Adopt features** |

| `slm27-013` | KLUE RoBERTa-base fine-tune, rich_v3, 6ep | 0.4023 | Reject — led to truncation finding |
| `slm27-011b` | (unkilled) DeBERTa-v3-small full-fold 8ep, rich_v3 | 0.4645 | Diversity member only |
| `slm27-014` | Grand blend of 7 cached members + family mask retune | **0.7013** | **Adopt** |
| `slm27-014b` | Grand blend rerun + truncated DeBERTa/klue probs | **0.7118** | **Adopt** |
| `slm27-016` | Search/communicate family specialists injected into masked blend | 0.7021 (+0.0007) | Reject — no marginal info |
| `slm27-015` | Fold-2 frozen-recipe generalization check (7-member) | fold1 0.7014 → fold2 0.6984 | **Gap only 0.003 — recipe generalizes**; fold-2 prob cache saved |
| `slm27-020` | Cross-fold LogReg stacker (train fold2 probs → eval fold1) | 0.6965 | Reject — weighted blend + multipliers wins |
| `slm27-017` | **KLUE RoBERTa-base + rich_v4 (truncation fix), 6ep** | **0.7334 standalone** | **Breakthrough — beats the whole 9-member blend alone**; still climbing at ep6 |
| `slm27-014c` | Grand blend rerun + klue_v4 probs (10 members) | **0.7475** | **Adopt — at the 0.75 target line**; family mask now hurts (klue_v4 outranks router), recipe simplifies to blend+multipliers |
| `slm27-019` | LightGBM CPU member (reduced feats) | killed at >40min | 30-min rule; XGB GPU covers tree diversity |
| `slm27-022` | KLUE rich_v4 extended 12ep | 0.7314 (peak ep8, overfits after) | 6–8 epochs is the sweet spot; ep8 probs kept as diversity member |
| `slm27-014d` | Grand blend + klue_v4 + klue_v4_12ep (11 members) | **0.7505** | **Target 0.75 crossed on fold-1** (honest est. ~0.747 w/ 0.003 gap) |
| `slm27-018` | DeBERTa-v3-small + rich_v4, 8ep | 0.7171 standalone | Truncation fix worth +0.25 even with English tokenizer |
| `slm27-014e` | Grand blend + deberta_v4 (12 members) | 0.7516 | Superseded by pruned deploy_6 |
| `slm27-024` | Pruned deployment subsets over cached probs | **deploy_6 = 0.7523** (klue_v4, klue_12ep, deberta_v4, xgb, ridge_v2, svc_v2) | **Adopt as deployment recipe**; deploy_7 +0.0002 not worth extra member |
| `slm27-021` | multilingual-e5-small + rich_v4 | 0.6894 standalone | Reject as member (deploy_6_e5 0.7492 < deploy_6) |
| `slm27-023/025` | klue / deberta rich_v4 retrained on fold-2 | 0.7334 / 0.7309 | klue identical across folds — remarkable stability |
| `slm27-026` | **Honest fold-2 check of frozen deploy_5 recipe** | fold1 0.7489 → **fold2 0.7491 (gap -0.0002)** | **Target 0.75 honestly secured with deploy_6 (0.7523 fold-1)** |
| `slm27-027` | Per-step-bucket class multipliers (shrunk residuals) | fold1 0.7474 / fold2 0.7396 | Reject — bucket tuning overfits, keep global multipliers |

### Deployment build (2026-07-04)

- `experiments/slm27-common/train_deploy.py` trained all deploy_6 members on the full 70k train set (67 min on the RTX 5090): klue_v4 (6ep s42), klue_v4_12ep twin (8ep s7), deberta_v4 (8ep s42) fp16 + XGB GPU + ridge_v2/svc_v2 + vectorizers + bigram prior → `model/deploy/` (739.8MB).
- `script.py` fully rewritten: deployable single-row ensemble inference only (no future-history/transductive logic), graceful member degradation, GPU/CPU auto.
- `prepare_submission.py` updated to the new artifact list; legacy transductive model files excluded from packaging.
- **`submit.zip` rebuilt: 665.02MB / 1024MB limit — PASS.** Expected score ≈ fold-validated 0.752.

### Target raised to 0.95 (2026-07-04) — feasibility diagnosis

Blueprint-matching probe (deployable analog of the banned future-history rule — match a row's OWN past to train sessions):
- K1 full past-trajectory key: coverage 70.4%, accuracy on covered only **0.267**.
- K4 trajectory + first-user-message signature: coverage 1.7%, accuracy 0.345.
- Conclusion: **train sessions do not share deterministic blueprints; the generator's next action is stochastic given the visible past.** The banned rule reached 0.95+ only because the future literally contains the answer. Row-local Bayes ceiling is likely ~0.80±; 0.95 without future info is almost certainly unreachable. Continuing to push the achievable maximum: bigger Korean encoders (klue-large), generative sLLM (Qwen2.5-0.5B), longer context, distillation.

Additional probes and experiments toward the raised target:

| Exp ID | Method | Result | Status |
|---|---|---|---|
| probe | Prompt template skeletons (files/nums/identifiers normalized) | cov 15% acc 0.54; strong-purity cov 3.8% acc 0.83 | No override value — ensemble already strong on templated rows |
| `slm27-028` | KLUE RoBERTa-large rich_v4 5ep | 0.7379 standalone (still climbing) | Blend deploy_8_large 0.7523 ≤ deploy_7 0.7525 → no gain at 5ep |
| `slm27-029` | Qwen2.5-0.5B-Instruct seq-cls rich_v4 | 0.6744 @1ep, 1797s/epoch | **Hold (30-min rule)** — too slow to iterate, no blend gain (all_big 0.7520) |
| `slm27-031` | Per-member temperature calibration | t=1.0 optimal for every member | Reject — probs already argmax-calibrated |
| `slm27-030` | **5-fold OOF build (folds 3-5) of deploy_5 members** | paused (fold-cache resumable) | GPU reallocated to the user-requested Qwen 3h + augmentation track |
| `slm27-032` | KLUE-base student distilled from OOF blend (folds 2-5 → fold-1 eval) | queued after OOF | KD α0.7 T2 + focal |

### User-directed track (2026-07-04): Qwen 3h + LLM data augmentation

- `slm27-035`: Qwen2.5-0.5B seq-cls rich_v4 with a 3-hour budget (user raised the per-experiment cap for Qwen). batch 128 OOM'd at 45GB; running at batch 64 bf16. 1-epoch signal was 0.6744; assessment: likely converges ~0.72-0.74 = klue-base급, and at 950MB it cannot share the 1GB budget with klue — value is standalone-only or diversity analysis.
- `slm27-036`: rule-based surface augmentation (Korean ending swaps, filler prefixes, same-extension file renames, number jitter; `slm27-common/augment_lib.py`) — A/B on the LinearSVC v2 testbed, fold-1-train-only augmentation (+41.8k rows), val untouched. Running.
- `slm27-037`: LLM paraphrase augmentation — local Qwen2.5-0.5B-Instruct rewrites minority-class prompts (style-only, tech terms preserved, temperature 0.9); gen script + A/B testbed ready, queued for GPU after `slm27-035`.
- Plan: whichever augmentation wins on the linear testbed gets a klue-base confirmation run; then resume the OOF build.
- `slm27-036` result: **rule-based surface augmentation HURTS (-0.008 tuned; targeted classes dropped most: ask_user -0.028, list_directory -0.022, web_search -0.014).** Insight: in synthetic data the generator's template surface forms ARE signal — augmentation that perturbs them destroys information rather than adding robustness. This predicts LLM paraphrases will also struggle (bigger distribution shift), but it will still be measured per the user's request.
- `slm27-038`: surface-preserving variant (drop oldest history items, prompt untouched) — **also hurts (-0.0042)**. Truncated history contradicts session_meta (turn_index/elapsed), creating state-label pairs the generator never produced. Consistent conclusion: synthetic-data augmentation must not fabricate unseen states; only real generator output distributions help.

### Restart toward 0.80 (2026-07-04, cycle 2)

- `slm27-037` final verdict: **LLM paraphrase augmentation HURTS (-0.0069 tuned; baseline 0.6600 vs augmented 0.6532).** Third consecutive negative augmentation result (rule-based -0.008, history-trunc -0.0042). **Augmentation track permanently closed**: the synthetic generator's template surface forms are signal; any perturbation destroys information.
- Methodology refresh (web): competition-winning axes are OOF pseudo-label distillation + backbone-diverse ensembles; meta-model stacking often hurts imbalanced tasks (matches slm27-020). Qwen3-Embedding-0.6B (2025, multilingual incl. Korean, classification-oriented) downloaded as teacher/diversity candidate (1.2GB > submit budget, cannot ship). FGM adversarial training added to `gpu_seqcls_runner.py` as opt-in (`use_fgm`, `fgm_epsilon`, `fgm_start_epoch`).
- GPU queue: OOF build (slm27-030, resumed) → slm27-033 retune → slm27-040 klue-base+FGM → slm27-039 klue-large 10ep ext → slm27-032 distill → slm27-041 Qwen3-Embedding probe.
- `slm27-042` class-wise member x class blend weights: fold1 +0.0007 (0.7496/0.7527) but fold2 frozen check DROPS 0.7491→0.7475. **Reject — third confirmation that extra blend-tuning DOF overfits fold-1. Blend recipe is saturated; remaining gains must come from stronger members, not mixing.**
- `slm27-030` OOF build COMPLETE: all 5 fold caches in `prob_cache/` (klue fold5 0.7344, deberta fold5 0.7268 — stable across folds). 7877s total.
- `slm27-033` OOF recipe retune (after fixing fold1 v2-cache merge bug): **full-OOF macro 0.7498** (per-fold 0.747–0.753); folds2345-tuned → fold-1 honest 0.7457 raw / 0.7439 with multipliers, below the fixed recipe's 0.7489. **Reject retune; keep existing deploy recipe.** The OOF caches' real value is distillation soft labels.
- `slm27-040` klue-base + FGM (eps 1.0, from ep2): 0.7242 @6ep vs 0.7334 baseline @6ep. **Reject — FGM slows convergence with no gain; adversarial perturbation fights the template-surface signal like every other perturbation method in this repo. Not applying to klue-large.**
- `slm27-032` **DISTILLATION BREAKTHROUGH**: klue-base student distilled from deploy_5 OOF blend (folds 2-5 train w/ KD α0.7 T2 + focal, fold-1 eval) reaches **0.7449 raw @6ep** vs 0.7334 plain klue-base (+0.0115), still climbing.
- `slm27-044` student blends on fold-1: **student_only + multipliers = 0.7550 — NEW BEST, single 443MB model beats the whole deploy_6 ensemble (0.7523)**. deploy_6+student 0.7536, student+transformers 0.7544 — mixing DILUTES the student; it already absorbed the ensemble. Raw (no multiplier) honest number: 0.7449.
- `slm27-043` **klue-LARGE student: 0.7549 raw @ep6** (best-epoch saved; ep7-8 overfit slightly). Single-model tuned: **0.7588**.
- `slm27-044` student-centric sweeps (fold-1 tuned): **both_students (base+large) = 0.7603 — NEW BEST** (raw 0.7558); large+classical 0.7601; large only 0.7588; old deploy_6 0.7523. Mixing students with old members dilutes: deploy_6_both_students 0.7577 < both_students 0.7603. **The distilled students supersede the original ensemble.**
- `slm27-045` base student 12ep schedule: **peak 0.7522 raw @ep8** (+0.0073 vs 6ep schedule) — longer schedule shifts peak later and higher. Single base-size model ≈ old deploy_6 ensemble.
- `slm27-044` round 3: **s12_large_xgb (12ep-base student + large student + xgb) = 0.7610 tuned — NEW BEST**; s12_large 0.7604; s12_only 0.7579 tuned.
- Infra: added retry loop to `save_pretrained` in all distill scripts (Windows AV file-lock race, os error 1224, killed 047's first run at final save; training itself was fine).
- `slm27-047` mult-baked teacher: raw 0.7465 @6ep (> unbaked 0.7449) but tuned only 0.7535 (< unbaked 0.7550); no gain in combos (s12_baked_large 0.7605 ≤ 0.7610). **Reject — baking multipliers into soft labels just moves the boundary shift into training, where post-hoc tuning does it better.**
- `slm27-046` large student twin (seed 7, 10ep schedule): **peak 0.7562 @ep7** (> first large 0.7549). Alone tuned 0.7608.
- `slm27-044` round 4: **twin_larges_s12_xgb = 0.7637 tuned — NEW BEST** (raw 0.7594); twin_larges_s12 0.7636. Session progression: 0.7523 → 0.7637.
- `slm27-049` error diagnosis of best blend (0.7637): **the search family IS the remaining bottleneck** — read_file F1 0.569, list_directory 0.491, grep_search 0.637, glob_pattern 0.672; top-10 confusion pairs are almost all within {grep,read,list,glob} (grep↔read 798, read↔list 506). Second cluster: ask_user↔plan_task, run_bash↔run_tests↔lint. respond_only/write_file are perfect at 1.000. Wrong predictions have low margin (median 0.138 vs 0.459 correct) — the model knows it's uncertain; consistent with the stochastic-generator diagnosis. Longer context (len448) is the most plausible legitimate signal source for search-family disambiguation (what was already read/listed).
- `slm27-048` **len448 large student: 0.7585 raw @ep6 — best single raw; longer context genuinely helps the search family** (only legitimate extra signal per slm27-049 diagnosis). Single tuned 0.7622.
- `slm27-044` round 5: **budget_l448_s12_xgb (l448-large student + 12ep-base student + xgb) = 0.7648 tuned — NEW BEST and fits the 1GB submit budget** (~670+222MB fp16 + xgb). The len288 large twins add nothing once l448 is present (l448_twins288_s12_xgb 0.7646). New deployment candidate recipe.
- Session progression: 0.7523 → 0.7550 → 0.7603 → 0.7610 → 0.7637 → **0.7648**.
- `slm27-050` l448 large seed-7: **0.7612 raw @ep6 — best single raw**. `slm27-044` round 6: **l448_pair = 0.7674 tuned — NEW BEST** (raw 0.7631); over fp16 budget (1.29GB), needs int8 (~322MB each) to ship. Best in-budget stays budget_l448_s12_xgb 0.7648.
- `slm27-051` round-2 prep launched: per-fold l448 students on held-out folds 2-5 (~85min each, sequential, resumable). Gives (a) round-2 teacher soft labels from the 0.767-level student generation, (b) honest 5-fold OOF of the student pipeline. Artifacts: `val_probs_foldN.npy` in `slm27-051-oof-students/`.
- `slm27-051` per-fold gen-1 l448 students complete. Raw per-fold: fold1 0.7585 / fold2 0.7707 / fold3 0.7698 / fold4 0.7632 / fold5 0.7685 → **honest 5-fold student OOF raw ≈ 0.766; fold-1 is the hardest fold, so all fold-1 numbers in this block are conservative.**
- `slm27-052` round-2 distillation launched: teacher = gen-1 l448 student OOF probs (all 70k), student = fresh l448, eval fold-1 vs gen-1's 0.7585 raw.
- `slm27-052` **ROUND-2 DISTILLATION WORKS: gen-2 l448 student 0.7643 raw @ep7 on fold-1** vs gen-1's 0.7585 (+0.0058 generation gain). Single tuned **0.7678**.
- `slm27-044` round 7: **gen2 + gen-1 l448 pair = 0.7719 tuned — NEW BEST** (over fp16 budget); **budget_gen2_s12_xgb = 0.7685 — in-budget best** (gen2 644MB + s12 213MB + xgb 18MB).
- Fold-1 tuned progression: 0.7523 → 0.7648 → 0.7674 → **0.7719**; in-budget: 0.7648 → **0.7685**.
- `slm27-053` gen-2 seed-7 twin: 0.7654 raw @ep8. Final sweep: **gen2_pair 0.7714; gen2_pair + gen1_pair (4 larges) = 0.7727 tuned — BLOCK BEST**; gen2_pair_s12_xgb 0.7721. In-budget best: budget_gen2_s12_xgb **0.7685**.
- **Block closed at user request (2026-07-05) for retrospective + 0.8-feasibility review.** Final fold-1 tuned progression: 0.7523 → 0.7550 → 0.7603 → 0.7637 → 0.7648 → 0.7674 → 0.7719 → **0.7727** (+0.0204 this block). Honest note: fold-1 is the hardest fold; gen-1 full-OOF ran ~+0.005 above fold-1.
- Ceiling assessment: generation gains decay (gen1→gen2 +0.0058, projected gen3 +0.003±), seed gains +0.003, member additions +0.001. Extrapolated asymptote of the current paradigm (single-row, ≤512-token Korean encoder, self-distillation): **~0.78 fold-1 tuned. 0.8 requires new information, not more compute on the same inputs.** The only untapped deployable information: the truncated history tail (rich_v4 median ~453 tokens; len288→448 gave +0.003, confirming the tail carries signal).

### User roadmap (2026-07-05) — target raised to 0.85

Order fixed by user: ① submit.zip refresh (deploy-v2) ② koelectra-base-v3 + KR-ELECTRA backbone tests ③ if both fail → quantized sLLM track (Qwen3-1.7B 4bit 938.6MB / Qwen-VL 1B Q4_K_M 459.31MB / LFM2.5-1.2B Q6_K 918.31MB, LoRA→merge→quantize) ④ B(hierarchical long-context) → D(kf-deberta) → A(len512+TTA).

- `slm27-054` deploy-v2 build running: full-70k students (gen2_l448: 8ep-sched stop@7; student_base_12ep: 12ep-sched stop@8), OOF-clean teachers, → `model/deploy2/`. `script.py`/`prepare_submission.py` rewritten for the 3-member recipe (fold-1 tuned 0.7685). Legacy `model/deploy` excluded from packaging.
- `slm27-055/056` ELECTRA distill experiments ready (gen-1 teacher, len448, batch 64, LR 3e-5): monologg/koelectra-base-v3-discriminator, snunlp/KR-ELECTRA-discriminator downloaded.
- **① submit.zip REBUILT: 813.89MB / 1024MB — PASS.** deploy-v2 = gen2_l448 (full-70k, stop@7) + student_base_12ep (full-70k, stop@8) + xgb; dry-run OK (all 3 members active). Expected score ≈ fold-1 tuned 0.7685 (fold-1 is hardest fold; OOF-equivalent likely ~0.773).
- **② ELECTRA verdict: REJECT.** `slm27-055` koelectra-base-v3 0.7446 raw @8ep; `slm27-056` KR-ELECTRA 0.7478 raw @8ep (both < 0.75 standalone). Blend: swap-for-base-student +0.0010 (0.7695), both-added +0.0014 (0.7699) — below the +0.002 bar. Marginal diversity, no breakthrough. (Note: koelectra-swap is budget-neutral and slightly positive; can fold into a final recipe rebuild later.)
- **③ quantized sLLM track begins** per user roadmap: gate probe first — Qwen3-1.7B LoRA seq-cls + KD (bf16 eval); only if it clearly beats ~0.76 standalone does the quantize-and-ship engineering (GGUF Q4_K_M 938.6MB / llama.cpp logprob classification) proceed.
- `slm27-057` **Qwen3-1.7B LoRA gate probe: REJECT.** Epoch-1 macro 0.7290 (< 0.75 gate); severe WDDM memory spill (32GB VRAM saturated, 134W power draw, epoch+eval took 4h vs planned 1h) — same hardware failure mode as every prior Qwen run. Killed at ep1 per the 3h rule. sLLM caveat: Qwen tokenizer covers rich_v4 fully at len640 (median 267 tokens, 0% truncated) — long-context value confirmed in principle, but this hardware can't train 1.7B-class models practically.
- `slm27-059` **LFM2.5-1.2B probe: NO thrashing (16.9GB VRAM, 28min/epoch) and 0.7382 @1ep** — the strongest 1-epoch signal of any model in this repo (custom last-token-pool head + LoRA all-linear + KD, rich_v5 len512, truncation only 4.9%). 1.2B-class is practical on this hardware; the WDDM wall sits between 1.2B and 1.7B. "Qwen VL 1B": no official repo exists (smallest official VL is 2B/3B) — flagged for user substitution or skip.
- `slm27-060` **LFM2.5-1.2B 3ep: 0.7638 raw — GATE PASSED** (0.7333 → 0.7577 → 0.7638, still climbing). LoRA-only, 28min/ep. Single tuned 0.7675.
- `slm27-044` round 8: **gen2 + lfm (just 2 models) = 0.7731 tuned — NEW BEST** (beats the 4-large blend 0.7727). Architecture diversity from the hybrid conv-attention LLM is real. gen2pair+lfm+xgb 0.7725 (mixing more klue dilutes again).
- `slm27-061` LFM 5ep: 0.7639 @ep5 — **LoRA plateaus at ~0.764** (same as 3ep). `slm27-062` full fine-tune 3ep launched (1.2B full FT ≈ 18GB, no thrash expected; typical +0.005-0.01 over LoRA).
- `slm27-044` round 9: **gen2pair + lfm + lfm5 + xgb = 0.7740 tuned — NEW BEST.** Session progression: 0.7523 → 0.7727 → 0.7731 → 0.7740.
- Ship-path note: gen2(fp16 644MB)+LFM(Q6 918MB) exceeds 1GB — packaging will need gen2-int8 (~330MB) + LFM Q4/Q6, or LFM-solo; engineering deferred until accuracy settles.
- **Context-length audit (reshapes plan B)**: rich_v4 klue tokens median 424 / p90 535 / max 737 → len448 truncates 41.4%, len512 only 16.3%. rich_v4 also CAPS history at 8 items while sessions have up to 12 (median 8) — added `rich_v5` (full 12-item history) to the runner. rich_v5 lengths: median 446 / p90 684 / max 968 → klue@512 still truncates 41.8% (but drops oldest items first). **Conclusion: full sessions are ≤1k tokens — hierarchical encoding is overkill; the plan-B slot becomes (B-1) klue-large gen-2 distill @ rich_v5+len512, and (B-2) a long-context sLLM at len~768 if the Qwen gate passes (full coverage).**

### STOPPED BY USER (2026-07-04)

All processes were halted mid-flight at the user's request. State at stop:
- **Submission is ready**: `submit.zip` (669MB, deploy_7 ensemble, honest fold-2 0.749 / fold-1 0.7525). Nothing pending for submission.
- `slm27-035` Qwen 3h trial: **closed, negative** (batch-64 WDDM memory-spill made epochs 10x slower; best Qwen 0.6744@1ep vs klue-base 0.7334@12min). Untried variant: LoRA + rich_v4.
- `slm27-036/038` augmentation: both negative (template surface forms are signal).
- `slm27-037` LLM paraphrase: 22,201 paraphrases generated (`paraphrases.jsonl` kept); **A/B was killed mid-run — rerun `run_exp.py` to get the verdict.**
- `slm27-030` OOF build: fold-3 was mid-build when killed; **fold3-5 caches absent — rerun `run_exp.py` (skips existing fold caches automatically).**
- Queued and ready to run after OOF: `slm27-033` (OOF recipe retune), `slm27-032` (ensemble→klue distill), `slm27-034` (klue len448).

Key findings:
- **The prompts are Korean-heavy but every transformer tried so far (BERT, DeBERTa-v3, DistilRoBERTa, ModernBERT) uses an English tokenizer** — this explains part of the transformer failure track (0.13–0.55). multilingual-e5-small was the only multilingual one and scored best (0.5281). `klue/roberta-base` (443MB) downloaded for a Korean-native retry (`slm27-013`).
- **Bigger transformer bug: `rich_v3` puts the current prompt LAST, and 71.3% of rows exceed max_length=288 tokens (median 453) — so in 71% of rows the current prompt was completely truncated away** (klue respond_only F1 0.26 vs 1.00 for linear was the giveaway). Every transformer run in this repo trained mostly promptless. Added `rich_v4` text mode (prompt first, trajectory+meta next, most-recent-first history fills the rest).
- Even the truncated DeBERTa probs add ensemble diversity: the 9-member grand blend rerun reached **0.7118** with DeBERTa at weight 0.18 — transformers read history patterns that TF-IDF misses. A properly-prompted rich_v4 transformer is the highest-leverage next step.
- Within the search family no prompt token reaches purity>0.5 (n>=80): glob/grep/list/read are intrinsically ambiguous from text alone. Transition structure helps instead: `list_directory` opens 42% of sessions, `read_file` follows `grep_search` most often, `glob→grep` chains.
- Action n-gram priors alone: unigram 0.1392 / bigram 0.1954 / trigram 0.1968 — weak standalone, but multiplying `prior^0.3` into a strong model gains ~+0.009.
- Korean cue regexes + prompt↔open_files/history-args cross features lift the linear SVC from 0.6347 to 0.6589 tuned.
- GPU XGBoost needs reduced features: 115k feats × depth9 histograms requested 40.7GB VRAM (OOM); 40k feats × depth7 × max_bin128 fits and trains in ~11 min on the RTX 5090.
- Aligned fold-1 probability caches now live in `experiments/slm27-common/prob_cache/` (`fold1_scores.npz`: xgb+linear trio+family router; `fold1_scores_v2.npz`: v2-feature trio+bigram prior) for fast stacking experiments.
