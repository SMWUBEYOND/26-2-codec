# x265 기반 cv_reader 확인 기록 (2026-12-16)

> HM으로 바꾸기 전의 기록이다. 현재 결정과 사용법은 `../README.md`를 본다.

| 파일 | 용도 | GPU |
|---|---|---|
| `check_hevc_inputs.py` | 3번: cv_reader 실제 출력 확인 | 불필요 |
| `cope_delta_encoder.py` | 4번: CoPE Δ-Encoder 단독 실행, 출력 shape·파라미터 수 확인 (`python cope_delta_encoder.py`) | 불필요 (torch, torchvision만 있으면 됨) |
| `DELTA_ENCODER_SPEC.md` | Δ-Encoder의 논문 근거 / 임시값 / 논문 내 충돌 정리 | |

---

# HEVC 입력 규격 확인 (체크리스트 3번)

실습실 Linux PC에서 실행한다. 이 Windows PC에는 ffmpeg가 없고, cv_reader 설치 스크립트가 bash로 FFmpeg를 빌드하는 방식이다.

## 1. cv_reader 설치 (OneVision-Encoder 저장소)

```bash
git clone https://github.com/EvolvingLMMs-Lab/OneVision-Encoder.git
cd OneVision-Encoder/llava_next/Compressed_Video_Reader
bash install.sh
cv_reader -h
```

- install.sh는 FFmpeg 5.1 소스를 받아 HEVC 디코더 파일(hevcdec.c 등)을 패치본으로 덮어쓴 뒤 빌드한다.
- 주의: patch.sh는 `hevcdsp_template.c`를 복사하지만, 저장소의 파일 이름은 `hevcdsp_template.cpp`다. 복사 에러가 나면 이 부분을 먼저 확인한다.

### 1-1. Kaggle에서 install.sh가 실패했을 때 (2026-12-16 확인)

Kaggle 로그에서 에러 두 개가 났다.

| 에러 | 원인 (근거) | 해결 |
|---|---|---|
| `cp: cannot stat .../hevcdsp_template.c` | patch.sh는 `.c`를 복사하는데 저장소 파일은 `hevcdsp_template.cpp`다 (저장소 ffmpeg_patch 폴더 목록). `yes \| cp` 파이프 때문에 실패해도 설치가 계속된다. 결과: **잔차(128+res) 패치가 빠진 채 빌드됨** | `.cpp`를 `.c` 이름으로 직접 복사 |
| `mathops.h:125: Error: operand type mismatch for 'shr'` | FFmpeg 5.1의 인라인 어셈블리가 binutils 2.41 이상과 충돌. Kaggle은 binutils 2.42 (설치 로그). FFmpeg 수정 커밋 effadce "Fixes assembling with binutil as >= 2.41", n5.1에는 없고 n5.1.11 태그에는 있음 | n5.1.11의 `mathops.h` 한 파일만 덮어쓰기 |

FFmpeg 버전 전체를 5.1.11로 올리지 않는 이유: 패치 파일(hevcdec.c 등)이 5.1 기준 통째 교체본이라, 다른 버전에 덮으면 맞지 않을 수 있다.

이어서 빌드 (같은 Kaggle 세션, 소스가 남아 있을 때):

```bash
%%bash
set -e
cd /kaggle/working/OneVision-Encoder/llava_next/Compressed_Video_Reader/ffmpeg
cp -f ffmpeg_patch/hevcdsp_template.cpp ffmpeg_source/libavcodec/hevcdsp_template.c
grep -n "128 +" ffmpeg_source/libavcodec/hevcdsp_template.c
wget -q -O ffmpeg_source/libavcodec/x86/mathops.h https://raw.githubusercontent.com/FFmpeg/FFmpeg/n5.1.11/libavcodec/x86/mathops.h
grep -c "__builtin_constant_p" ffmpeg_source/libavcodec/x86/mathops.h
cd ffmpeg_source
make -j"$(nproc)"
make install
cd ../..
pip3 install .
cv_reader -h
```

## 2. 시험용 HEVC 영상 만들기 (B-프레임, 계층 GOP 포함)

```bash
ffmpeg -nostdin -y -f lavfi -i testsrc2=size=448x256:rate=30 -t 4 -pix_fmt yuv420p \
  -c:v libx265 -x265-params "keyint=32:bframes=7:b-pyramid=1:temporal-layers=1" test.mp4
ffmpeg -nostdin -y -i test.mp4 -c:v copy -bsf:v hevc_mp4toannexb test.hevc
```

Kaggle 실행에서 확인된 것 (2026-12-16, ffmpeg 6.1.1, x265 3.5):
- `-nostdin`이 없으면 `%%bash` 셀에서 ffmpeg가 다음 줄을 입력으로 읽어 버려 `-i: command not found`가 난다.
- `temporal-layers` 없이 인코딩하면 TemporalId가 **전부 0**이다 (120픽처, TRAIL_R 53 / TRAIL_N 56).
- `temporal-layers=1`을 켜면 **TemporalId 0: 64개, 1: 56개**. 1이 된 56개는 기본 인코딩에서 TRAIL_N(참조 안 되는 프레임)이던 56개와 수가 같고, NAL 유형이 TSA_N으로 바뀐다.
  → x265 3.5에서는 b-pyramid를 켜도 TemporalId가 **0/1 두 단계**만 나온다 (참조됨 / 참조 안 됨).

## 3. 실행

```bash
python check_hevc_inputs.py test.mp4 test.hevc
```

## 4. 결과에서 볼 것

| 항목 | 기대 (코드 기준) | 실제 결과 |
|---|---|---|
| mv_shape | (H/4, W/4, 4), int32 | |
| B 프레임 L1 MV | 0이 아닌 값이 있음 | |
| residual_shape | (H, W, 3), uint8. 패치된 디코더가 쓴 "128 + 코덱 잔차" 프레임을 RGB로 변환한 값 | |
| residual 값 분포 | P/B 프레임에서 128 근처가 대부분이어야 함 (`residual_share_near_128`) | |
| 계수가 없는 블록 | 128로 채워지는지, 예측 화면이 섞여 보이는지 (`debug_residual_XXX.png`로 눈으로 확인) | |
| TemporalId | NAL 헤더에서 0 이상 여러 값 | |
| 프레임 수 | NAL 픽처 수와 cv_reader 프레임 수가 같은지 | |

`[cv_reader] HEVC frame N: no AV_FRAME_DATA_MOTION_VECTORS side-data`가 출력되면 MV 내보내기가 동작하지 않는 것이다. 패치된 hevcdec.c는 `export_side_data`를 확인하는데 h264_api.cpp는 `flags2 +export_mvs`를 설정하므로, 이 경우 그 부분을 맞춰야 한다.

## 5. Kaggle 실행 결과와 cv_reader 문제 (2026-12-16)

영상: testsrc2 448×256, 120프레임. `test_tl` = B-프레임 + temporal-layers=1, `test_p` = bframes=0.

정상:
- 프레임 수 120 = NAL 픽처 수 120. I/P/B 개수(4/28/88)가 x265 로그와 같음.
- MV `(64, 112, 4)` int32 (H/4, W/4, [L0x, L0y, L1x, L1y]), residual `(256, 448, 3)` uint8.
- `residual_y` (Y 평면 원본)는 `cv_reader.read_video`에는 없고 `cv_reader.api.read_video_cb(path, callback, 0)`에만 있다 (h264_api.cpp 183~192줄, 903~904줄).

문제 1. B-프레임이 있으면 MV가 다른 프레임에 붙는다
- 증거: test_tl에서 I-프레임에 MV가 있고(L0 27%), P-프레임 28개 중 25개에 L1 MV, 마지막 2프레임은 MV 없음. test_p(디코딩 순서 = 출력 순서)에서는 I의 MV = 0, P의 L1 = 0으로 정상.
- 원인 (ffmpeg_patch/hevcdec.c): `hevc_export_mvs_side_data`가 `s->ref->tab_mvf`(방금 디코딩한 픽처)를 읽어 `rframe`(이번에 출력되는 프레임)에 붙인다 (1823, 3650~3652줄). 출력은 `hevc_frame_start`에서 새 픽처 디코딩 전에 정해진다 (3170줄). 스트림 끝의 flush 출력(3597줄)에서는 새로 디코딩한 픽처가 없어 MV가 안 붙는다.

문제 2. residual은 순수 잔차가 아니다
- 패치는 `add_residual`만 `dst = clip(128 + res)`로 바꾼다 (hevcdsp_template.cpp 55줄). 잔차가 코딩되지 않은 블록(skip 등)은 예측값이 그대로 남고, 디블로킹/SAO(`ff_hevc_hls_filter`, hevcdec.c 2634~2715줄)도 그대로 적용된다.
- 실측 (`residual_y`): Y==128 비율 4~8%, 최빈값 126~131. "대부분 128"이 아니다.
- 참고: RGB `residual`은 sws_scale YUV420P→RGB24 변환값이라 판정에 쓰면 안 된다.

## 6. 수정 패치 `cv_reader_fix.py` (2026-12-16, Kaggle에서 확인 완료)

`patch.sh`로 복사된 FFmpeg 소스(`ffmpeg/ffmpeg_source/libavcodec`)의 `hevcdec.c`, `hevcdec.h`, `hevc_refs.c`를 고친다. 바꿀 위치를 정확히 1번씩 찾지 못하면 아무것도 쓰지 않고 멈춘다.

| 문제 | 수정 |
|---|---|
| MV가 다른 프레임에 붙음 | `ff_hevc_output_frame`에서 프레임을 내보낼 때 그 프레임 자신의 `tab_mvf`로 MV를 붙인다 (unref로 `tab_mvf`가 해제되기 전). 아직 디코딩 전인 현재 픽처가 바로 출력되는 경우만 디코딩 끝에서 붙인다. |
| 잔차 없는 블록에 예측값이 남음 | 인트라 예측 함수를 128 채우기로 교체, 인터/스킵 CU는 예측 직후 CU 영역을 128로 채움 → 잔차 없는 곳 = 128 |
| 디블로킹/SAO 적용됨 | `avctx->skip_loop_filter = AVDISCARD_ALL` (FFmpeg 5.1 `ff_hevc_hls_filter`가 이 값으로 두 필터를 모두 건너뜀) |

한계: 8비트 기준. PCM 블록은 그대로. 디코더 스레드 1개 기준 (cv_reader는 스레드 수를 따로 지정하지 않음 = FFmpeg 기본값).

Kaggle 적용 (cv_reader를 빌드한 노트북, `/kaggle/working/cv_reader_fix.py`를 먼저 올림):

```bash
%%bash
set -e
cd /kaggle/working/OneVision-Encoder/llava_next/Compressed_Video_Reader
python /kaggle/working/cv_reader_fix.py .
cd ffmpeg/ffmpeg_source
make -j"$(nproc)" > /kaggle/working/make_fix_log.txt 2>&1 || { grep -n "error" /kaggle/working/make_fix_log.txt | head -30; exit 1; }
make install >> /kaggle/working/make_fix_log.txt 2>&1
cd ../..
rm -rf build src/*.egg-info   # setuptools는 h264_api.cpp가 안 바뀌면 build/ 안의 예전 .so를 그대로 씀
pip3 install --no-cache-dir --force-reinstall --no-deps . 2>&1 | tail -2
echo "== 빌드 완료 =="
```

확인 기준: B-프레임 영상에서 I-프레임 MV = 0, P-프레임 L1 = 0, 마지막 프레임까지 MV side-data 있음. `residual_y`에서 P/B 프레임은 128이 대부분이고 최빈값 128.

Kaggle 확인 결과 (수정 후, 2026-12-16):

| 항목 | test_p (B 없음) | test_tl (B 있음) | 수정 전 test_tl |
|---|---|---|---|
| I-프레임 중 MV 있는 수 | 0 / 4 | 0 / 4 | 4 / 4 |
| P-프레임 중 L1 있는 수 | 0 / 116 | 0 / 28 | 25 / 28 |
| B-프레임 중 L1 있는 수 | - | 88 / 88 | 59 / 88 |
| MV 없는 프레임 경고 | 없음 | 없음 | 118, 119번 |
| P/B `residual_y` 최빈값 | 128 | 128 | 126~131 등 |
| `residual_y == 128` 비율 (앞 12프레임) | 0.88~0.95 | 0.87~0.99 | 0.04~0.08 |

주의: 수정 후 다시 설치할 때 `build/`를 지우지 않으면 setuptools가 예전 `.so`를 복사한다 (md5 동일 확인).

## 7. 2단계 수정: 참조 정보 내보내기 (2026-12-16, Kaggle에서 확인 완료)

`cv_reader_fix.py`가 2단계로 바뀌었다. 인자는 이제 `Compressed_Video_Reader` 폴더다 (`python cv_reader_fix.py .`). 1단계가 이미 적용된 소스에서는 2단계만 적용된다.

- 디코더: `AVMotionVector.flags`(libavutil/motion_vector.h에 "Currently unused")의 위 32비트 = 이 프레임 POC, 아래 32비트 = 블록이 참조하는 프레임 POC. 참조 POC는 블록이 속한 CTB의 참조 목록 `rpl_tab[ctb]->refPicList[L].list[ref_idx]`에서 읽는다 (`tab_mvf`와 같은 시점, unref 전).
- cv_reader (`read_video_cb` 경로만):
  - `ref_idx` (H/4, W/4, 2) int32: [L0, L1] 참조 목록 안 번호, 없으면 -1
  - `ref_poc` (H/4, W/4, 2) int32: [L0, L1] 참조 프레임 POC (`ref_idx == -1`이면 0, 의미 없음)
  - `poc`: 이 프레임 POC (MV side-data가 없으면 None)
- `h264_api.cpp`가 바뀌므로 FFmpeg `make`와 cv_reader 재빌드 둘 다 필요. `build/` 삭제 필수.

인코더: `config_qwen3vl_2b()`는 잔차 Y 1채널 (`residual_y`)을 받는다. `cvreader_residual_to_float`는 (H, W) 입력을 (H, W, 1)로 바꾼다.

Kaggle 확인 결과 (test_tl.mp4, 2026-12-16):
- 결과 키에 `poc`, `ref_idx`, `ref_poc` 추가됨. 앞 20프레임의 POC = 출력 순서 0~19.
- I(poc 0): 참조 없음. P: L1 참조 없음, L0 참조는 모두 자기보다 작은 POC. B: L0은 작은 POC, L1은 큰 POC.
- 없는 POC를 참조한 프레임 0개, 참조 없이 MV만 있는 경우 0개.
- 참조되는 프레임: POC 0, 2, 4, 6, 8, 9, 11, 13, 16, 19 (앞 16프레임 기준). 홀수 POC 1, 3, 5, 7 등은 한 번도 참조되지 않음 → TemporalId 1(TSA_N)과 일치.
- POC 2, 6, 11 같은 B-프레임은 다른 B-프레임이 참조한다 (예: POC 1이 0·2·4를 참조). 즉 참조 구조로는 "I/P → 참조되는 B → 참조 안 되는 B" 세 단계가 보이지만, NAL TemporalId는 0/1 두 단계뿐이다. 당시에는 이를 근거로 참조 구조로 계층을 계산하자고 제안했으나, **이후 팀 결정은 HM의 실제 NAL TemporalId(0~3 목표)를 쓰는 것이다.**
