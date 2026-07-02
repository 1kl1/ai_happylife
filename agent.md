# AI Agent 행동(Action) 의사결정 예측 챌린지 - AI Agent Guide

## 1. 대회 개요 및 목표 (Competition Overview & Goal)
- **대회명**: 2026 AI·SW중심대학 디지털 경진대회 : AI부문 (DACON)
- **핵심 목표**: AI 코딩 에이전트 세션의 특정 시점에 기록된 상태 데이터를 바탕으로, **에이전트가 다음에 수행할 행동(Action)을 14개 클래스 중 하나로 예측**하는 경량·고속 의사결정 AI 모델 설계 및 구현.
- **배경**: 복잡한 생성이나 장문 추론 이전 단계에서, 제한된 연산 자원 및 짧은 지연 시간 내에 에이전트의 주요 탐색·수정·실행·대화 행동 분기 및 의도를 판단.

---

## 2. 데이터 구성 및 예측 대상
- **입력 피처 구성**:
  1. `current_prompt`: 현재 사용자 발화 텍스트
  2. `history`: 직전까지의 대화 및 행동 이력 (멀티턴 텍스트/시퀀스)
  3. `session_meta`: 요금제, 잔여 토큰 예산, 작업공간 상태 등 세션 메타정보 (정형 데이터)
- **예측 타겟**: 파일 읽기·검색·수정, 셸 명령 실행, 테스트 실행, 사용자 질문 등 총 **14개 행동(Action) 클래스**.

---

## 3. 평가 지표 (Evaluation Metric)
- **공식 평가 지표**: **Macro-F1 Score** (14개 클래스에 대한 Macro-averaged F1)
  \[
  \text{Macro-F1} = \frac{1}{N} \sum_{i=1}^{N} F1_i \quad (N=14)
  \]
- **전략적 함의**: 특정 다수 클래스에 편향된 예측을 방지하고 소수 불균형 클래스에 대한 성능 보장이 최종 스코어에 결정적으로 작용함. Class Imbalance 대응(클래스 가중치, Focal Loss, Stratified Sampling 등) 필수.

---

## 4. 제출 및 시스템 제약 조건 (Constraints & Environment)
본 대회는 예측 결과 파일이 아닌 **추론 코드(`script.py`)와 모델 가중치를 포함한 압축 파일(`submit.zip`)을 제출하는 코드 제출 대회**입니다.

### 4.1. 평가 서버 사양 및 제한
- **OS**: Ubuntu 22.04.5 LTS
- **Hardware**: NVIDIA T4 GPU (VRAM 16GB), 3 vCPU, 12GB RAM
- **Python / CUDA**: Python 3.11.15 / CUDA 12.8
- **네트워크**: **인터넷 접속 비활성화 (오프라인 환경)** → 패키지 설치 이후 외부 API 호출, 허깅페이스 온라인 다운로드 불가 (모든 사전학습 모델 가중치는 `submit.zip` 내에 동봉 필수).
- **실행 시간 제한**:
  - 패키지 설치 (`pip install -r requirements.txt`): 최대 **10분 이내**
  - 추론 코드 실행 (`python script.py`): 최대 **10분 이내**
- **용량 제한**: `submit.zip` 최대 **1GB 이내**

### 4.2. 제출 디렉토리 구조 (`submit.zip`)
```
submit.zip
├── model/                 # 사전 학습 모델 가중치 및 토크나이저 파일 저장
│   └── (예: pytorch_model.bin, config.json 등)
├── script.py              # 평가 서버에서 자동 실행될 실행 코드 (data/ 로드 -> output/submission.csv 생성)
└── requirements.txt       # 오프라인 환경에서 설치할 패키지 명시 (평가 서버 기본 탑재 패키지 활용 권장)
```

---

## 5. Iterative Development Setting (반복적 개선 워크플로우)
본 프로젝트는 **실험 -> 로컬 검증 -> 속도/용량 최적화 -> 제출** 사이클을 빠르게 반복할 수 있도록 설계되었습니다.

### Phase 1: 로컬 검증 체계 구축 (Exploratory & Validation Setup)
- [ ] 데이터 분포 분석 (EDA): 14개 클래스의 불균형 정도 파악 및 텍스트 시퀀스 길이 탐색.
- [ ] **Stratified K-Fold** 교차 검증 파이프라인 구성 (Macro-F1 공식 산식과 동일한 로컬 검증 함수 `src/metrics.py` 적용).
- [ ] 베이스라인 전처리 파이프라인 구성 (`current_prompt`, `history`, `session_meta` 병합 전략).

### Phase 2: 베이스라인 모델 실험 (Modeling & Iteration)
- [ ] **텍스트 기반 경량 LLM/Encoder 모델**: DeBERTa-v3-xsmall/small, RoBERTa 등 16GB VRAM 및 1GB 제출 용량 제한에 적합한 모델 선정.
- [ ] **정형+비정형 하이브리드 모델**: 임베딩 피처 + `session_meta` 피처 결합 후 LightGBM / XGBoost / CatBoost 또는 Multimodal MLP 융합.
- [ ] 클래스 불균형 해결을 위한 Loss Function 조정 (Weighted Cross Entropy, Focal Loss 등).

### Phase 3: 고속 추론 및 경량화 최적화 (Inference Acceleration)
- [ ] 10분 이내 대용량 테스트 데이터 추론 보장을 위한 배치 사이즈 최적화 및 동적 패딩(Dynamic Padding).
- [ ] 필요 시 ONNX Runtime / TensorRT 변환 또는 FP16/INT8 양자화를 통한 속도 최적화.

### Phase 4: 후처리 및 앙상블 (Post-processing & Ensemble)
- [ ] OOF(Out-Of-Fold) 예측 기반 앙상블 가중치 최적화.
- [ ] 확신도가 낮은 예측에 대한 정형 피처 기반 임계값 보정(Threshold Tuning).
