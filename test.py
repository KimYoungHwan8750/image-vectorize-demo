import os
import onnxruntime as ort
from transformers import AutoTokenizer
import numpy as np

# 1. 환경 설정 (CUDA + cuDNN 경로 강제 인식)
cuda_bin = r"F:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\bin"
# pip install nvidia-cudnn-cu12 후 실제 생성된 경로를 확인하여 추가하세요
cudnn_bin = r"F:\Users\younghwan\anaconda3\envs\embed\Lib\site-packages\nvidia\cudnn\bin"

for path in [cuda_bin, cudnn_bin]:
    if os.path.exists(path):
        os.add_dll_directory(path)
        os.environ['PATH'] = path + os.pathsep + os.environ['PATH']

# 2. 경로 설정
MODEL_DIR = r"F:\project\models"
MODEL_PATH = os.path.join(MODEL_DIR, "model_fp16.onnx")

# 3. 모델 로드 옵션 (그래프 최적화 충돌 방지)
options = ort.SessionOptions()
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC

try:
    session = ort.InferenceSession(
        MODEL_PATH, 
        sess_options=options,
        providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
    )
    
    # [수정] AutoTokenizer 대신 기반 모델인 xlm-roberta-base 토크나이저를 사용합니다.
    # 이렇게 하면 로컬의 config.json 호환성 문제를 완벽히 우회할 수 있습니다.
    tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
    print("✅ 모델 및 토크나이저 로드 성공! (GPU 가속 활성)")
except Exception as e:
    print(f"❌ 여전히 로드 실패: {e}")
    exit()

def get_text_embedding(text: str):
    # 1. 텍스트 토큰화 (attention_mask는 생성되지만 사용하지 않습니다)
    inputs = tokenizer(text, return_tensors="np", padding=True, truncation=True, max_length=512)
    
    # 2. 이미지 더미 데이터 생성 (1, 3, 224, 224)
    dummy_pixel_values = np.zeros((1, 3, 512, 512), dtype=np.float32)
    
    # 3. 모델이 요구한 이름(['input_ids', 'pixel_values'])만 정확히 피딩
    onnx_inputs = {
        "input_ids": inputs["input_ids"], # 텍스트 데이터
        "pixel_values": dummy_pixel_values # 이미지 더미 데이터
    }
    
    # 4. 추론 실행
    # jina-clip-v2는 멀티모달 출력을 내보내므로 첫 번째 결과(텍스트 임베딩)를 선택합니다.
    outputs = session.run(None, onnx_inputs)
    embedding = outputs[0]
    
    # 5. 정규화 (유사도 계산 최적화)
    norm = np.linalg.norm(embedding)
    return embedding / norm if norm > 0 else embedding

# 테스트 실행 부분
if __name__ == "__main__":
    test_phrase = "아이폰 16 디자인 유출 정보"
    try:
        vector = get_text_embedding(test_phrase)
        print(f"\n✨ 드디어 성공! 추출된 벡터 차원: {vector.shape}")
        print(f"✨ 벡터 샘플 (앞 5개): {vector[0][:5]}")
    except Exception as e:
        print(f"❌ 최종 단계 에러: {e}")

# 4. 테스트 실행
if __name__ == "__main__":
    test_phrase = "아이폰 16 디자인 유출 정보"
    try:
        vector = get_text_embedding(test_phrase)
        print(f"\n✨ 성공! 추출된 벡터 차원: {vector.shape}")
        print(f"✨ 벡터 샘플: {vector[0][:5]}")
    except Exception as e:
        print(f"❌ 추론 중 에러: {e}")