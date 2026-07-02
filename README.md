# 2026 AI·SW중심대학 디지털 경진대회 : AI부문 베이스라인

본 리포지토리는 DACON **AI Agent 행동(Action) 의사결정 예측 챌린지**를 위한 반복적 개발(Iterative Development) 환경 및 베이스라인 코드입니다.

## 📁 디렉토리 구조
```
├── agent.md                 # 대회 목표, 평가 지표(Macro-F1), 제약 조건 및 반복적 개선 체크리스트
├── README.md                # 프로젝트 안내 문서
├── requirements.txt         # 추론 및 실행에 필요한 패키지 목록
├── script.py                # 평가 서버 자동 실행용 추론 스크립트 (data/ -> output/submission.csv)
├── src/
│   ├── metrics.py           # 공식 평가 지표(Macro-F1) 계산 및 검증 유틸리티
│   └── utils.py             # 시드 고정 및 데이터 처리 유틸리티
├── data/                    # 경진대회 데이터 (평가 서버에서 자동 연결/생성됨)
├── model/                   # 학습 완료된 모델 가중치 및 토크나이저 저장소
└── output/                  # 최종 예측 파일 submission.csv 생성 디렉토리
```

## 🚀 빠른 시작 (Quick Start)

### 1. 환경 설정
```bash
pip install -r requirements.txt
```

### 2. 로컬 검증 (Local Validation)
`src/metrics.py`를 사용하여 실제 검증 데이터셋에 대한 14개 클래스 Macro-F1 스코어를 확인할 수 있습니다.

### 3. 평가 서버 추론 테스트 (`script.py`)
로컬에서 평가 서버 환경을 시뮬레이션하여 실행 시간(10분 이내) 및 정상 출력 생성 여부를 테스트합니다.
```bash
python script.py
```
실행 완료 시 `output/submission.csv` 파일이 정상 생성됩니다.

## 📊 평가 지표 (Evaluation Metric)
- **Macro-F1 Score**: 14개 행동(Action) 클래스에 대해 각각 F1 스코어를 계산한 뒤 단순 산술 평균(Macro Average)을 적용합니다. 클래스 불균형 문제를 신경 써서 소수 클래스 예측 정확도를 확보하는 것이 핵심입니다.
