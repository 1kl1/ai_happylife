"""[DACON AI Agent Action Prediction] 자동 제출 폴더/압축 패키징 스크립트 (prepare_submission.py)

이 스크립트는 대회 제출 규격에 맞게 `submission/` 폴더를 준비하고 최종 제출용 `submit.zip`을 자동 생성 및 검증합니다.

수행 단계:
1. 필수 파일 및 디렉토리 존재 확인 (`script.py`, `requirements.txt`, `model/`)
2. 임시 `submission/` 디렉토리 생성 및 깨끗한 복사 (불필요한 .DS_Store, __pycache__ 제외)
3. 평가 서버에서 실행될 파일들이 zip 루트 구조에 오도록 `submit.zip` 압축 생성
4. 1GB 용량 제한 검증 및 최종 패키지 요약 리포트 출력
"""

import os
import shutil
import zipfile
import sys

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

def prepare_submission():
    print("=" * 60)
    print(" 📦 DACON 제출용 폴더 및 압축 파일 자동 준비 스크립트")
    print("=" * 60)
    
    base_dir = os.path.abspath(os.path.dirname(__file__))
    submission_dir = os.path.join(base_dir, "submission")
    zip_path = os.path.join(base_dir, "submit.zip")
    
    # 1. 필수 구성 요소 확인
    required_files = ["script.py", "requirements.txt"]
    required_dirs = ["model"]
    required_model_files = [
        os.path.join("deploy2", "recipe.json"),
        os.path.join("deploy2", "classical.joblib"),
        os.path.join("deploy2", "xgb_model.ubj"),
        os.path.join("deploy2", "bigram_prior.json"),
        os.path.join("deploy2", "gen2_l448"),
        os.path.join("deploy2", "student_base_12ep"),
    ]
    
    print("\n[Step 1] 필수 파일 및 디렉토리 검증 중...")
    missing_items = []
    for f in required_files:
        if not os.path.exists(os.path.join(base_dir, f)):
            missing_items.append(f)
            
    model_dir = os.path.join(base_dir, "model")
    if not os.path.exists(model_dir):
        missing_items.append("model/ (폴더 없음)")
    else:
        for mf in required_model_files:
            if not os.path.exists(os.path.join(model_dir, mf)):
                missing_items.append(f"model/{mf}")
            
    if missing_items:
        print(f"❌ [에러] 제출을 위한 필수 항목이 누락되었습니다: {missing_items}")
        print("💡 팁: 모델 학습/생성 스크립트(`python train.py` 또는 실험 스크립트)를 실행하여 모델 가중치를 준비해 주세요.")
        sys.exit(1)
    print("  ✅ 모든 필수 항목(script.py, requirements.txt, model/) 및 훈련된 모델 가중치 확인 완료.")
    
    # 2. `submission/` 폴더 초기화 및 복사
    print("\n[Step 2] `submission/` 스테이징 폴더 준비 중...")
    if os.path.exists(submission_dir):
        shutil.rmtree(submission_dir)
    os.makedirs(submission_dir, exist_ok=True)
    
    # 제외할 불필요 파일 목록 (.pyc, 캐시, OS 숨김파일, 주피터 노트북, 구버전 transductive 모델 아티팩트)
    ignore_patterns = shutil.ignore_patterns(
        "*.pyc", "__pycache__", ".DS_Store", "*.git*", "*.ipynb",
        "tfidf_logreg.pkl", "terminal_rich_logreg.pkl", "terminal_ensemble_logreg.joblib",
        "step_prior.json", "train_id_action.json", "fallback_policy.json",
        "deploy",  # legacy deploy-v1 members are superseded by model/deploy2
    )
    
    # 복사할 항목 목록 (src/ 폴더가 있다면 추가)
    items_to_copy = required_files + required_dirs
    if os.path.exists(os.path.join(base_dir, "src")):
        items_to_copy.append("src")
        
    for item in items_to_copy:
        src_path = os.path.join(base_dir, item)
        dst_path = os.path.join(submission_dir, item)
        if os.path.isdir(src_path):
            shutil.copytree(src_path, dst_path, ignore=ignore_patterns)
        else:
            shutil.copy2(src_path, dst_path)
            
    print(f"  ✅ `submission/` 폴더에 복사 완료: {items_to_copy}")
    
    # 3. 제출용 zip 압축 (압축 해제 시 루트에 위치하도록 구성)
    print("\n[Step 3] 최종 제출 파일 `submit.zip` 생성 중...")
    if os.path.exists(zip_path):
        os.remove(zip_path)
        
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(submission_dir):
            # 불필요 디렉토리 배제
            dirs[:] = [d for d in dirs if d not in ("__pycache__",)]
            for file in files:
                if file.endswith((".pyc", ".ipynb")) or file == ".DS_Store":
                    continue
                file_path = os.path.join(root, file)
                # submission/ 폴더 자체는 zip 경로에서 제외하여 루트에 위치시킴 (리눅스 호환을 위해 슬래시 통일)
                arcname = os.path.relpath(file_path, submission_dir).replace("\\", "/")
                zf.write(file_path, arcname)
                
    # 4. 검증 리포트
    zip_size_bytes = os.path.getsize(zip_path)
    zip_size_mb = zip_size_bytes / (1024 * 1024)
    max_size_mb = 1024.0  # 1GB 제한
    
    print("\n[Step 4] 패키징 검증 결과")
    print("-" * 50)
    print(f"  📂 스테이징 디렉토리: {submission_dir}/")
    print(f"  🎁 최종 압축 파일: {zip_path}")
    print(f"  ⚖️ 압축 파일 용량: {zip_size_mb:.2f} MB / 최대 {max_size_mb} MB 제한")
    
    if zip_size_mb > max_size_mb:
        print("❌ [경고] 압축 파일 용량이 1GB를 초과했습니다! 경량 가중치 모델로 변경이 필요합니다.")
    else:
        print("🎉 [성공] 규격 검증 통과! DACON 대회 페이지에 `submit.zip`을 바로 제출하실 수 있습니다.")
    print("-" * 50)

if __name__ == "__main__":
    prepare_submission()
