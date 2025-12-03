#!/usr/bin/env python3
"""
F5-TTS Server (최종 수정본)
FastAPI 기반 Text-to-Speech 서버
- ref_file과 ref_text 필수 파라미터 처리
- 기본 음성 자동 생성
"""

import os
import time
import logging
from pathlib import Path
from typing import Optional
import io

import torch
import torchaudio
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import Response, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import psutil

# F5-TTS imports
try:
    from f5_tts.api import F5TTS
except ImportError:
    print("⚠️  F5-TTS 패키지를 찾을 수 없습니다.")
    print("   설치: pip install f5-tts --break-system-packages")
    exit(1)

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("server_tts")

# FastAPI 앱 생성
app = FastAPI(
    title="F5-TTS Server",
    description="F5-TTS 기반 고품질 TTS 서비스",
    version="1.0.1"
)

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 전역 변수
model = None
device = None
model_id = "SWivid/F5-TTS"
sample_rate = 24000

# 모델 로딩 상태
model_loaded = False


def initialize_model():
    """F5-TTS 모델 초기화"""
    global model, device, model_loaded
    
    try:
        logger.info("=" * 50)
        logger.info("🚀 F5-TTS Server 시작 중...")
        logger.info("=" * 50)
        
        # 디바이스 설정
        if torch.cuda.is_available():
            device = torch.device("cuda")
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"📱 GPU 감지: {gpu_name}")
        else:
            device = torch.device("cpu")
            logger.info("📱 CPU 모드로 실행")
        
        # 메모리 정보
        process = psutil.Process()
        memory_info = process.memory_info()
        logger.info(f"💾 현재 메모리 사용량: {memory_info.rss / 1024 / 1024:.1f} MB")
        
        # F5-TTS 모델 로드
        logger.info(f"📦 F5-TTS 모델 로딩 중: {model_id}")
        logger.info("⏳ 첫 실행 시 모델 다운로드로 1-2분 소요될 수 있습니다...")
        
        # F5TTS 인스턴스 생성
        model = F5TTS()
        
        model_loaded = True
        
        # 메모리 사용량 재확인
        memory_info = process.memory_info()
        logger.info(f"💾 모델 로드 후 메모리: {memory_info.rss / 1024 / 1024:.1f} MB")
        
        logger.info("=" * 50)
        logger.info("✅ F5-TTS 모델 로딩 완료!")
        logger.info(f"🎉 F5-TTS Server 준비 완료! (포트: 8500)")
        logger.info("=" * 50)
        
    except Exception as e:
        logger.error(f"❌ 모델 로딩 실패: {e}")
        import traceback
        logger.error(traceback.format_exc())
        model_loaded = False


# 서버 시작 시 모델 로드
@app.on_event("startup")
async def startup_event():
    """서버 시작 시 모델 초기화"""
    logger.info("")
    logger.info("╔═══════════════════════════════════════════╗")
    logger.info("║   F5-TTS Server                           ║")
    logger.info("║   포트: 8500                              ║")
    logger.info("║   모델: F5-TTS (API v1.0.1)               ║")
    logger.info("╚═══════════════════════════════════════════╝")
    logger.info("")
    initialize_model()


@app.get("/")
async def root():
    """루트 엔드포인트 - 서버 정보"""
    return {
        "service": "F5-TTS Server",
        "version": "1.0.1",
        "model": model_id,
        "device": str(device) if device else "not initialized",
        "model_loaded": model_loaded,
        "sample_rate": sample_rate,
        "api_notes": "ref_file and ref_text are required parameters",
        "endpoints": {
            "health": "/health",
            "synthesize": "/synthesize (POST)",
            "docs": "/docs"
        }
    }


@app.get("/health")
async def health_check():
    """헬스 체크 엔드포인트"""
    process = psutil.Process()
    memory_info = process.memory_info()
    
    health_info = {
        "status": "ok" if model_loaded else "loading",
        "model_loaded": model_loaded,
        "device": str(device) if device else "not initialized",
        "model_id": model_id,
        "sample_rate": sample_rate,
        "memory_mb": round(memory_info.rss / 1024 / 1024, 1),
    }
    
    if torch.cuda.is_available():
        health_info["gpu_memory_allocated"] = f"{torch.cuda.memory_allocated() / 1024**2:.1f} MB"
        health_info["gpu_memory_reserved"] = f"{torch.cuda.memory_reserved() / 1024**2:.1f} MB"
    
    return health_info


@app.post("/synthesize")
async def synthesize_speech(
    text: str = Form(...),
    ref_audio: Optional[UploadFile] = File(None),
    ref_text: Optional[str] = Form(None),
    speed: float = Form(1.0),
):
    """
    텍스트를 음성으로 변환
    
    Parameters:
    - text: 생성할 텍스트 (필수)
    - ref_audio: 참조 음성 파일 (선택, 미제공 시 자동 생성)
    - ref_text: 참조 음성의 텍스트 (선택, 미제공 시 text의 앞부분 사용)
    - speed: 음성 속도 (기본값 1.0, 범위 0.5-2.0)
    
    Note: F5-TTS API는 ref_file과 ref_text를 필수로 요구합니다.
          사용자가 제공하지 않으면 자동으로 기본값을 생성합니다.
    """
    if not model_loaded:
        raise HTTPException(
            status_code=503, 
            detail="모델이 아직 로딩되지 않았습니다. 잠시 후 다시 시도해주세요."
        )
    
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="텍스트를 입력해주세요")
    
    # 임시 파일 추적 (정리용)
    temp_files = []
    
    try:
        start_time = time.time()
        logger.info(f"📝 TTS 요청: '{text[:50]}...' (길이: {len(text)})")
        
        # 참조 오디오 처리
        ref_audio_path = None
        final_ref_text = None
        
        if ref_audio and ref_text:
            # 사용자가 둘 다 제공한 경우
            ref_audio_path = f"/tmp/ref_audio_{int(time.time())}.wav"
            with open(ref_audio_path, "wb") as f:
                content = await ref_audio.read()
                f.write(content)
            temp_files.append(ref_audio_path)
            
            final_ref_text = ref_text
            logger.info(f"🎭 Voice Cloning 모드")
            logger.info(f"   - 참조 텍스트: '{ref_text[:30]}...'")
            
        else:
            # 기본 참조 음성 자동 생성
            logger.info("ℹ️  기본 음성 모드 (참조 음성 자동 생성)")
            
            # 참조 텍스트: 생성할 텍스트의 앞부분 사용 (최대 50자)
            final_ref_text = text[:50] if len(text) > 50 else text
            
            # 참조 오디오: 짧은 무음 생성
            silence_duration = 1.0  # 1초
            silence_samples = int(sample_rate * silence_duration)
            silence_audio = torch.zeros(1, silence_samples)
            
            ref_audio_path = f"/tmp/default_ref_{int(time.time())}.wav"
            torchaudio.save(ref_audio_path, silence_audio, sample_rate)
            temp_files.append(ref_audio_path)
            
            logger.info(f"   - 자동 생성된 참조 텍스트: '{final_ref_text[:30]}...'")
        
        # TTS 생성
        logger.info("🎤 음성 생성 중...")
        
        try:
            # F5-TTS 추론 (ref_file과 ref_text 항상 제공)
            logger.debug(f"🔍 infer() 호출:")
            logger.debug(f"   - ref_file: {ref_audio_path}")
            logger.debug(f"   - ref_text: {final_ref_text[:30]}...")
            logger.debug(f"   - gen_text: {text[:30]}...")
            logger.debug(f"   - speed: {speed}")
            
            result = model.infer(
                ref_file=ref_audio_path,
                ref_text=final_ref_text,
                gen_text=text,
                speed=speed
            )
            
            logger.debug(f"🔍 infer() 반환 타입: {type(result)}")
            if isinstance(result, tuple):
                logger.debug(f"🔍 튜플 길이: {len(result)}")
                for i, item in enumerate(result):
                    item_type = type(item)
                    if isinstance(item, (np.ndarray, torch.Tensor)):
                        shape_info = f"shape={getattr(item, 'shape', '?')}"
                    else:
                        shape_info = str(item)
                    logger.debug(f"   - result[{i}]: {item_type} - {shape_info}")
            
            # 반환값 처리 (여러 형태 대응)
            if isinstance(result, tuple):
                if len(result) == 2:
                    audio_data, final_sample_rate = result
                elif len(result) == 3:
                    audio_data, final_sample_rate, _ = result
                elif len(result) == 1:
                    audio_data = result[0]
                    final_sample_rate = sample_rate
                else:
                    logger.warning(f"⚠️  예상치 못한 반환값 개수: {len(result)}")
                    audio_data = result[0]
                    final_sample_rate = sample_rate
            else:
                # 단일 값 반환
                audio_data = result
                final_sample_rate = sample_rate
            
            logger.info("✅ infer() 성공")
            
        except TypeError as e:
            # 파라미터 이름이 다를 경우 대체 시도
            logger.warning(f"⚠️  파라미터 오류, 대체 방법 시도: {e}")
            
            try:
                result = model.infer(
                    ref_audio=ref_audio_path,
                    ref_text=final_ref_text,
                    text=text,
                    speed=speed
                )
                
                # 반환값 처리
                if isinstance(result, tuple):
                    if len(result) >= 2:
                        audio_data, final_sample_rate = result[0], result[1]
                    else:
                        audio_data = result[0]
                        final_sample_rate = sample_rate
                else:
                    audio_data = result
                    final_sample_rate = sample_rate
                
                logger.info("✅ 대체 방법 성공")
            except Exception as e2:
                logger.error(f"❌ 대체 방법도 실패: {e2}")
                raise
        
        # 오디오 데이터 타입 확인 및 변환
        if isinstance(audio_data, np.ndarray):
            audio_tensor = torch.FloatTensor(audio_data)
        elif isinstance(audio_data, torch.Tensor):
            audio_tensor = audio_data.float()
        else:
            audio_tensor = torch.FloatTensor(audio_data)
        
        # 차원 확인 및 조정
        if audio_tensor.dim() == 1:
            audio_tensor = audio_tensor.unsqueeze(0)
        
        # 임시 파일에 WAV 저장 (torchaudio가 BytesIO를 지원하지 않음)
        temp_wav_path = f"/tmp/output_{int(time.time())}.wav"
        temp_files.append(temp_wav_path)
        
        torchaudio.save(
            temp_wav_path,
            audio_tensor,
            final_sample_rate,
            format="wav"
        )
        
        # 임시 파일을 메모리로 읽기
        with open(temp_wav_path, "rb") as f:
            audio_bytes = f.read()
        
        elapsed_time = time.time() - start_time
        audio_size = len(audio_bytes)
        logger.info(f"✅ TTS 변환 완료")
        logger.info(f"   - 처리 시간: {elapsed_time:.2f}초")
        logger.info(f"   - 샘플레이트: {final_sample_rate}Hz")
        logger.info(f"   - 오디오 크기: {audio_size / 1024:.1f} KB")
        
        # 임시 파일 정리
        for temp_file in temp_files:
            if os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                    logger.debug(f"🗑️  임시 파일 삭제: {temp_file}")
                except Exception as cleanup_error:
                    logger.warning(f"⚠️  임시 파일 삭제 실패: {temp_file} - {cleanup_error}")
        
        # WAV 파일 반환
        return Response(
            content=audio_bytes,
            media_type="audio/wav",
            headers={
                "X-Processing-Time": str(round(elapsed_time, 2)),
                "X-Sample-Rate": str(final_sample_rate),
                "X-Device": str(device),
            }
        )
        
    except Exception as e:
        logger.error(f"❌ TTS 변환 실패: {e}")
        import traceback
        logger.error(traceback.format_exc())
        
        # 에러 발생 시에도 임시 파일 정리
        for temp_file in temp_files:
            if os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except:
                    pass
        
        raise HTTPException(
            status_code=500, 
            detail=f"TTS 변환 중 오류 발생: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "="*50)
    print("F5-TTS Server 시작")
    print("="*50 + "\n")
    
    # 모델 먼저 초기화
    initialize_model()
    
    # 서버 실행
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8500,
        log_level="info"
    )