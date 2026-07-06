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
| **exp-10** | Trial 1 챔피언 5-Fold 앙상블 + 패키징 | 전체 70,000건 대상 5-Fold LightGBM + 확률 임계값 최적화 | **0.6201** | +0.1996 | 🏆 Champion | Trial 1(Iter 1~10) 최종 우승 파이프라인. 5개 폴드 모델 평균 예측 + 사후 가중치 보정으로 최고 성능 달성 및 `submit.zip` 패키징 완료. |
| **exp-11** | 소수 클래스 텍스트 증강 빠른 검증 | 훈련 fold에만 action cue 기반 synthetic text 추가 + SGD 빠른 검증 | **0.4649** *(20K quick)* | +0.0021 vs quick baseline | 🔍 Needs Full Validation | broad 증강은 빠른 subset에서 소폭 플러스였으나 conservative 증강은 -0.0043. LightGBM 전체 검증 전에는 제출 파이프라인 반영 보류. |
| **exp-12** | 빠른 확률 multiplier 재탐색 | SGD validation 확률에 Powell class multiplier 최적화 | **0.5515** *(full Fold 0)* | +0.0121 vs argmax | ✅ Strong Signal | 단순 증강보다 훨씬 큰 개선. 전체 70K Fold 0에서도 `list_directory`, `read_file` 승수를 높이고 `glob_pattern`을 낮추는 보정이 Macro-F1을 개선. |
| **exp-13** | LightGBM Fold-0 multiplier 검증 | LightGBM validation 확률에 기존/신규 multiplier 비교 | **0.5235** *(20K quick)* | +0.0181 vs argmax | ✅ Strong Signal | SGD뿐 아니라 LightGBM에서도 multiplier 재탐색이 유효. 기존 exp-10 weights는 약식 모델/부분 데이터와 스케일이 맞지 않아 하락. |
| **exp-14** | OOF 확률 캐시 기반 multiplier 튜닝 | Fold별 validation probability 저장 후 combined OOF에서 Powell 재탐색 | **0.5247** *(20K 2-Fold OOF)* | +0.0277 vs argmax | ✅ Strong Signal | fold 0/1 캐시를 합친 OOF에서도 개선 유지. 다음은 전체 70K 5-Fold OOF 캐시 생성 후 제출용 `post_weights.json` 후보 산출. |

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

### [exp-10] Trial 1 최종 챔피언 5-Fold 앙상블 및 제출 패키징 (Iter 10 - Grand Finale)
- **실험 경로**: `experiments/exp-10/`, `submission/script.py`, `submit.zip`
- **시도 가설**: 단일 폴드 검증을 넘어 전체 데이터 70,000건에 대한 5-Fold 교차검증 모델들의 예측 확률 평균(Soft-Voting Ensemble)에 최적 클래스 가중 승수(Post-Processing Multipliers)를 적용하면 예측 분산이 최소화되고 일반화 성능이 최고점에 도달할 것이다.
- **주요 파라미터**: Word TF-IDF(10K) + Char-WB TF-IDF(8K) + 33 정형/정규식 피처 + 5-Fold LightGBM Ensemble + SciPy Powell Multipliers.
- **전체 데이터셋 5-Fold Out-Of-Fold 최종 검증 결과**:
  - **Total Macro-F1**: **0.6201** (Accuracy: `0.63`)
  - **베이스라인(`exp-01`, 0.4205) 대비**: **+0.1996 향상 🚀**
  - **클래스별 최종 성능 요약**:
    - `respond_only`: **1.00**
    - `write_file`: **0.95**
    - `edit_file`: **0.86**
    - `apply_patch`: **0.77**
    - `run_bash`: **0.67**
    - `run_tests`: **0.63**
- **결론 및 패키징 검증**:
  - `submission/script.py` 가 실행 환경(경로)에 무관하게 동작하도록 robust 경로 탐색 구현.
  - 5개 폴드 모델 및 벡터라이저, 사후 가중치 JSON 파일 일체를 포함한 최종 제출 패키지(`submit.zip`, 140.5MB) 생성 완료.
  - Trial 1(전통 기계학습 & 피처 엔지니어링 집중)에서 설정한 목표를 완벽히 달성하였으며, 향후 데스크탑 5090 환경에서 Deep Learning / sLLM 파인튜닝을 진행할 Trial 2를 위한 완벽한 베이스 및 비교 기준점이 됨!

### [exp-11] 소수 클래스 텍스트 증강 빠른 검증 (Iter 11)
- **실험 경로**: `experiments/exp-11/`
- **시도 가설**: Macro-F1에서 손해가 큰 소수 클래스(`web_search`, `write_file`, `lint_or_typecheck`, `plan_task`, `ask_user`, `list_directory`)의 훈련 샘플에만 action-specific cue 텍스트를 추가하면 소수 클래스 recall이 개선될 것이다.
- **검증 방식**:
  - 전체 70,000건 중 stratified 20,000건 subset 사용.
  - 같은 Fold 0 validation을 고정하고, 훈련 fold에만 synthetic text를 추가.
  - 빠른 방향성 확인을 위해 `SGDClassifier(log_loss, class_weight='balanced')` 사용.
  - 메타 피처는 선형 모델 안정화를 위해 `StandardScaler` 적용.
- **빠른 검증 결과**:
  - baseline quick Macro-F1: **0.4628**
  - broad augmentation Macro-F1: **0.4649** (**+0.0021**)
  - conservative augmentation(`write_file`, `plan_task` only) Macro-F1: **0.4585** (**-0.0043**)
- **클래스별 관찰**:
  - broad 증강은 `write_file`, `plan_task`, `apply_patch`, `read_file` 쪽에는 일부 긍정 신호가 있었음.
  - `ask_user`, `list_directory`, `web_search`는 cue 주입이 오히려 precision/recall 균형을 흔들 수 있음.
- **결론 및 다음 액션**:
  - 단순 cue 기반 증강은 효과가 매우 작고 불안정하므로 바로 챔피언 제출 파이프라인에 반영하지 않음.
  - 다음 시도는 class별 무차별 증강보다 `web_search`/`lint_or_typecheck` 전용 threshold tuning, 또는 오분류 샘플 기반 hard-example 증강으로 좁히는 것이 타당함.

### [exp-12] 빠른 확률 Multiplier 재탐색 (Iter 12)
- **실험 경로**: `experiments/exp-12/`
- **시도 가설**: exp-11의 단순 증강 효과가 작았으므로, 이미 exp-09에서 효과가 검증된 클래스별 확률 multiplier를 빠른 SGD validation 확률 위에서 다시 탐색하면 더 안정적인 개선 신호를 얻을 수 있다.
- **검증 방식**:
  - exp-11과 동일한 stratified 20,000건 subset 및 Fold 0 validation 사용.
  - `SGDClassifier(log_loss, class_weight='balanced')`의 `predict_proba` 결과에 대해 SciPy Powell로 클래스별 multiplier 최적화.
  - validation fold 자체에서 최적화하므로 제출 성능 추정치가 아니라 방향성 탐침으로만 해석.
- **빠른 검증 결과**:
  - baseline argmax Macro-F1: **0.4628**
  - tuned multiplier Macro-F1: **0.4773** (**+0.0145**)
- **전체 70,000건 Fold 0 검증 결과**:
  - baseline argmax Macro-F1: **0.5394**
  - tuned multiplier Macro-F1: **0.5515** (**+0.0121**)
- **주요 multiplier 관찰**:
  - 20K 상향: `apply_patch` x1.579, `list_directory` x1.571, `ask_user` x1.552, `grep_search` x1.188, `plan_task` x1.161
  - 70K 상향: `list_directory` x1.897, `read_file` x1.374, `respond_only` x1.128, `grep_search` x1.102
  - 공통 하향 경향: `glob_pattern`, `lint_or_typecheck`, `run_tests`
- **결론 및 다음 액션**:
  - 현재 데이터 증강보다 후처리 확률 보정이 더 강한 개선 신호를 보임.
  - 다음 제출 지향 실험은 LightGBM OOF 확률을 저장한 뒤 Fold별/전체 OOF multiplier를 재탐색하고, 기존 exp-10 `post_weights.json`과 비교하는 방향이 유망함.

### [exp-13] LightGBM Fold-0 Multiplier 검증 (Iter 13)
- **실험 경로**: `experiments/exp-13/`
- **시도 가설**: exp-12의 multiplier 개선이 선형 SGD 모델에만 특화된 현상인지 확인하기 위해, exp-10과 같은 LightGBM 계열 validation 확률에서도 동일한 후처리 보정이 유효한지 검증한다.
- **검증 방식**:
  - exp-11/12와 같은 피처 추출 구조를 사용하되, 로컬 속도를 위해 부분 데이터 및 축소 피처로 검증.
  - raw argmax, 기존 `submission/model/post_weights.json`, validation에서 새로 탐색한 Powell multiplier를 같은 validation fold에서 비교.
- **빠른 검증 결과**:
  - 12K subset, 50 trees: raw **0.4636** -> tuned **0.4897** (**+0.0261**)
  - 20K subset, 80 trees: raw **0.5055** -> tuned **0.5235** (**+0.0181**)
  - 기존 exp-10 `post_weights.json`은 약식 모델/부분 데이터에서는 각각 **-0.0427**, **-0.0366** 하락.
- **클래스별 관찰**:
  - 20K 기준 새 multiplier는 `write_file` x1.742, `list_directory` x1.390, `lint_or_typecheck` x1.172, `grep_search` x1.163을 상향.
  - `list_directory` F1은 20K quick에서 0.38까지 개선되며, 후처리 보정의 주요 이득원으로 보임.
- **결론 및 다음 액션**:
  - LightGBM에서도 multiplier 재탐색이 안정적으로 플러스라서, 다음 단계는 exp-10 챔피언 5-Fold OOF 확률을 파일로 저장하고 전체 OOF 기준 `post_weights.json`을 재탐색하는 것.
  - 단, 부분 데이터/축소 모델에서 튜닝한 weight를 제출물에 직접 반영하지는 않는다.

### [exp-14] OOF 확률 캐시 기반 Multiplier 튜닝 파이프라인 (Iter 14)
- **실험 경로**: `experiments/exp-14/`
- **시도 가설**: fold별 validation 확률을 캐시해두고 combined OOF 확률에서 multiplier를 튜닝하면, exp-13의 단일 fold 과적합 위험을 줄이면서 제출용 후처리 재탐색 파이프라인에 가까워질 수 있다.
- **구현 내용**:
  - `artifacts/fold_{k}_probs.npz`에 fold별 `y_val`, `probs`, `classes`, raw score 저장.
  - `--skip-existing`, `--tune-only`, `--folds 0,1` 옵션으로 긴 학습을 끊어가며 이어갈 수 있게 구성.
  - 산출물은 `experiments/exp-14/.gitignore`로 Git 추적에서 제외.
- **빠른 검증 결과**:
  - 20K subset Fold 0: raw **0.5000** -> tuned **0.5204** (**+0.0203**)
  - 20K subset Fold 1: raw **0.4938** -> tuned **0.5277** (**+0.0339**)
  - 20K subset Fold 0+1 combined OOF: raw **0.4970** -> tuned **0.5247** (**+0.0277**)
- **주요 multiplier 관찰**:
  - 2-Fold OOF 기준 `web_search` x4.426, `respond_only` x2.633이 크게 상향됨.
  - `list_directory`, `lint_or_typecheck`, `ask_user` 등 소수 클래스의 F1도 안정적으로 방어됨.
- **결론 및 다음 액션**:
  - 후처리 multiplier 재탐색은 fold를 합쳐도 개선이 유지되어 현재 가장 유망한 개선축.
  - 다음 단계는 같은 exp-14 스크립트로 전체 70K 데이터의 5-Fold OOF probability cache를 생성하고, combined OOF 기준 최종 `post_weights.json` 후보를 산출하는 것.
  - 단, 20K subset weight는 제출물에 직접 반영하지 않는다.
