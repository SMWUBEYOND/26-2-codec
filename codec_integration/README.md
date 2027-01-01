# BEYOND · Qwen3-VL 연동 검증 실행 안내

**검증 범위:** RGB 앵커와 더미 Codec 특징을 Qwen3-VL-2B-Instruct에
연결하는 실험. 실제 HM 특징이나 학습된 모듈의 정확도 평가는 아님.

**1. 준비**

- 검증 환경: WSL Ubuntu, Conda `beyond`, RTX 3060 12GB, BF16, SDPA
- 로컬 체크포인트: `~/beyond/checkpoints/Qwen3-VL-2B-Instruct`
- 작업 폴더: `~/26-2-codec/codec_integration`
- 필수 샘플: `samples/anchor_frame_000.png`
- RGB 앵커 테스트에는 `ffmpeg`, `ffprobe`와 아래 원본 영상도 필요:
  `~/beyond/data/MotionBench/MotionBench/self-collected/xd9PcJ52osNgWGHa.mp4`

**1.1. RGB 샘플 준비**

샘플 PNG는 저장소에 포함하지 않음. 원본 영상을 로컬에 준비한 뒤
`codec_integration` 폴더에서 첫 프레임을 추출함.
이미 같은 PNG가 있다면 이 단계는 생략함.

```bash
mkdir -p samples
ffmpeg -v error -n -i "$HOME/beyond/data/MotionBench/MotionBench/self-collected/xd9PcJ52osNgWGHa.mp4" -map 0:v:0 -frames:v 1 -pix_fmt rgb24 samples/anchor_frame_000.png
```

`test_rgb_anchors`는 원본 영상과 PNG를 모두 사용함.
`test_variable_tokens`는 PNG와 로컬 체크포인트를 사용함.

**2. 실행**

`codec_integration` 폴더에서 아래 명령 중 필요한 것만 실행한다.
전체 재현 시에는 순서대로 실행하고 오류가 나면 중단한다.

```bash
conda activate beyond
cd ~/26-2-codec/codec_integration
python -B -u -m tests.test_codec_projector
python -B -u -m tests.test_rgb_anchors
python -B -u -m tests.test_codec_cache
python -B -u -m tests.test_deepstack
python -B -u -m tests.bench_codec_generation
```

**3. 검증 결과와 원본 로그**

| 항목 | 결과 | logs/ 아래 파일명 |
|---|---|---|
| Projector | 512→2048, 마스킹·그래디언트 PASS | codec_projector_20261225_161824.log |
| RGB 앵커 | 1장 2040토큰, 3장 6120토큰, PNG와 원본 0번 프레임 일치 | rgb_anchors_20261225_161552.log |
| 가변 토큰·Position ID·KV Cache | 5개 입력 길이에서 PASS. 최대 길이 4443, 이후 1토큰씩 처리 | codec_cache_20261225_155858.log |
| DeepStack | RGB와 Codec 위치 겹침 0. ON일 때 Prefill 3개, Decoding 0개 | deepstack_20261225_160831.log |
| 생성 비용 | 6개 조건 측정 완료 | bench_codec_20261225_160436.log |

**4. 결과 해석**

- 0·32·64번은 원본 H.264 영상의 임시 앵커다. 프레임 유형은 I·B·B이며 HM I-frame 확정값이 아니다.
- M=2392는 더미 슬롯 수다. 테스트에서 4개를 제외해 2388개를 넣었다. 실제 영상의 유효 토큰 수는 아니다.
- Codec 위치는 임시 연속 번호다. 프레임 ID·시간 기반 위치 설계는 별도 협의가 필요하다.
- RGB 1장 기준, 유효 Codec 토큰 0→2388개일 때 첫 토큰 시간 추정치는 347.4→777.2ms, 4토큰 생성 시간은 461.2→866.2ms, 최대 할당 VRAM은 4.357→4.732GiB였다.
- 시간은 워밍업 1회 후 3회 중앙값이다. 첫 토큰 시간은 두 번째 forward 시작 시점으로 근사했다. 영상 처리와 특징 추출은 제외했으므로 MotionBench 전체 처리 시간과 직접 비교하지 않는다.
