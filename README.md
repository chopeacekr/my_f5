# my_f5 - F5-TTS 한국어 TTS 서비스

F5-TTS(Flow Matching)를 사용한 고품질 Text-to-Speech 서버

## 🎯 특징

- ⭐ **고품질 음성**: Flow Matching 기반 자연스러운 음성 생성
- 🎭 **Zero-shot Voice Cloning**: 짧은 샘플로 음성 복제 가능
- 🌍 **다국어 지원**: 한국어, 영어, 중국어
- 🎛️ **속도 조절**: 0.5x ~ 2.0x 음성 속도 제어
- 🚀 **FastAPI**: 빠르고 안정적인 REST API
- 📦 **간편한 설치**: uv 패키지 매니저 사용

## 📋 요구사항

- Python 3.10 또는 3.11
- CUDA 지원 GPU (권장, CPU도 가능)
- 최소 4GB RAM (GPU), 8GB RAM (CPU)
- 디스크 공간 2GB 이상 (모델 파일)

## 🚀 빠른 시작

### 1. 설치

```bash
# 저장소 클론 (또는 파일 다운로드)
cd my_f5

# uv 설치 (없는 경우)
pip install uv

# 의존성 설치
uv sync
```

### 2. 서버 실행

```bash
# 서버 시작
uv run python server_tts.py
```

서버가 `http://localhost:8500`에서 실행됩니다.

### 3. API 문서 확인

브라우저에서 접속:
- Swagger UI: http://localhost:8500/docs
- ReDoc: http://localhost:8500/redoc

## 📖 사용법

### Python 클라이언트 사용

```python
from f5_client import F5TTSClient

# 클라이언트 생성
client = F5TTSClient(server_url="http://localhost:8500")

# 서버 상태 확인
health = client.health_check()
print(health)

# 기본 TTS
audio_data = client.synthesize(
    text="안녕하세요. F5-TTS 음성 합성입니다.",
    output_path="output.wav",
    speed=1.0
)

# Zero-shot Voice Cloning
audio_data = client.synthesize(
    text="이것은 복제된 목소리입니다.",
    ref_audio_path="reference.wav",
    ref_text="참조 음성에서 말하는 내용",
    output_path="cloned_output.wav",
    speed=1.0
)
```

### cURL 사용

```bash
# 기본 TTS
curl -X POST "http://localhost:8500/synthesize" \
  -F "text=안녕하세요" \
  -F "speed=1.0" \
  -o output.wav

# Voice Cloning
curl -X POST "http://localhost:8500/synthesize" \
  -F "text=복제된 음성입니다" \
  -F "ref_audio=@reference.wav" \
  -F "ref_text=참조 음성 텍스트" \
  -F "speed=1.0" \
  -o cloned.wav
```

## 🔧 API 엔드포인트

### GET `/`
서버 정보 조회

**응답:**
```json
{
  "service": "F5-TTS Server",
  "version": "1.0.0",
  "model": "SWivid/F5-TTS",
  "device": "cuda",
  "model_loaded": true,
  "sample_rate": 24000
}
```

### GET `/health`
서버 상태 확인

**응답:**
```json
{
  "status": "ok",
  "model_loaded": true,
  "device": "cuda",
  "model_id": "SWivid/F5-TTS",
  "sample_rate": 24000,
  "memory_mb": 2048.5
}
```

### POST `/synthesize`
텍스트를 음성으로 변환

**파라미터:**
- `text` (필수): 생성할 텍스트
- `ref_audio` (선택): 참조 음성 파일
- `ref_text` (선택): 참조 음성의 텍스트 (ref_audio 제공 시 필수)
- `speed` (선택): 음성 속도 (기본값 1.0, 범위 0.5~2.0)

**응답:**
- WAV 형식 오디오 파일
- 헤더:
  - `X-Processing-Time`: 처리 시간 (초)
  - `X-Sample-Rate`: 샘플레이트 (Hz)
  - `X-Device`: 사용된 디바이스 (cuda/cpu)

## 🎨 my-voice-lab 통합

### web.py에 추가

자세한 통합 가이드는 [WEB_INTEGRATION_GUIDE.md](WEB_INTEGRATION_GUIDE.md) 참조

간단 요약:
1. `f5_client.py`를 `api_clients/` 폴더에 복사
2. `web.py`에 F5TTSClient import
3. TTS 모델 딕셔너리에 "f5-tts" 추가
4. UI에 F5-TTS 선택지 추가

## ⚙️ 설정

### 포트 변경

`server_tts.py` 파일 마지막 부분:
```python
uvicorn.run(
    app,
    host="0.0.0.0",
    port=8500,  # 여기를 원하는 포트로 변경
    log_level="info"
)
```

### 모델 변경

`server_tts.py` 상단:
```python
model_id = "SWivid/F5-TTS"  # 다른 F5-TTS 모델로 변경 가능
```

## 📊 성능

### GPU (NVIDIA RTX 4060 Ti 기준)
- 첫 모델 로딩: ~10초
- 10초 오디오 생성: ~1-2초
- 메모리 사용: ~2GB VRAM

### CPU (Intel i7 8코어 기준)
- 첫 모델 로딩: ~20초
- 10초 오디오 생성: ~5-10초
- 메모리 사용: ~4GB RAM

## 🐛 트러블슈팅

### 모델 로딩 실패

```bash
# F5-TTS 재설치
pip uninstall f5-tts -y
pip install f5-tts --upgrade

# 캐시 삭제
rm -rf ~/.cache/huggingface/
```

### CUDA 오류

```bash
# PyTorch 재설치 (CUDA 버전에 맞게)
pip uninstall torch torchaudio -y
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 메모리 부족

CPU 환경에서 메모리 부족 시:
```python
# server_tts.py에서 배치 크기 조정
# 또는 긴 텍스트를 분할 처리
```

## 📚 참고 자료

- F5-TTS GitHub: https://github.com/SWivid/F5-TTS
- F5-TTS Paper: https://arxiv.org/abs/2410.06885
- Hugging Face Model: https://huggingface.co/SWivid/F5-TTS

## 📝 라이선스

MIT License

## 🤝 기여

이슈 및 PR 환영합니다!

## 작성자

조화평 (Peace Cho) - chopeacekr@gmail.com