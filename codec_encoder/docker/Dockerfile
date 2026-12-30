# syntax=docker/dockerfile:1
# HM 인코딩 + cv_reader 추출 + CPU Forward 환경 (팀 공통 beyond 환경과 분리)
# 빌드 (codec_encoder 폴더에서): docker build -f docker/Dockerfile -t beyond-codec .

# ---------- HM ----------
FROM ubuntu:24.04 AS hm
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake curl ca-certificates
# HM-18.0 = commit fb4486d5ab5d0cd3b6a71659c7d5eb4509f2a4ce
ARG HM_COMMIT=fb4486d5ab5d0cd3b6a71659c7d5eb4509f2a4ce
RUN mkdir -p /opt/HM && curl -fsSL "https://vcgit.hhi.fraunhofer.de/jvet/HM/-/archive/${HM_COMMIT}/HM.tar.gz" \
    | tar xz -C /opt/HM --strip-components=1
# GCC 13 은 TComLoopFilter.cpp 에서 array-bounds 경고를 내고 HM 은 경고를 오류로 처리한다.
# 소스는 그대로 두고 gcc 의 warnings-as-errors 설정만 뺀다 (결과는 check_codec_env.py 의 화면 해시로 확인).
RUN sed -i 's/^bb_enable_warnings( gcc warnings-as-errors /bb_enable_warnings( gcc /' /opt/HM/CMakeLists.txt \
    && grep -q '^bb_enable_warnings( gcc -Wno-sign-compare' /opt/HM/CMakeLists.txt \
    && cmake -S /opt/HM -B /opt/HM/build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /opt/HM/build -j6 --target TAppEncoder TAppDecoder
RUN mkdir -p /out && cp "$(find /opt/HM/bin -type f -name 'TAppEncoder*' | head -1)" /out/TAppEncoder \
    && cp "$(find /opt/HM/bin -type f -name 'TAppDecoder*' ! -name '*Analyser*' | head -1)" /out/TAppDecoder \
    && cp -r /opt/HM/cfg /out/cfg

# ---------- 패치된 FFmpeg 5.1 + cv_reader ----------
FROM ubuntu:24.04 AS cvreader
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends build-essential curl ca-certificates \
    bzip2 pkg-config python3 python3-dev python3-venv zlib1g-dev
ARG OVE_COMMIT=a6e05c0f7cf1ec819a34e5f64792a030ddd4f485
RUN mkdir -p /opt/ove && curl -fsSL "https://codeload.github.com/EvolvingLMMs-Lab/OneVision-Encoder/tar.gz/${OVE_COMMIT}" \
    | tar xz -C /opt/ove --strip-components=1
WORKDIR /opt/ove/llava_next/Compressed_Video_Reader
RUN mkdir -p ffmpeg/ffmpeg_source && curl -fsSL https://ffmpeg.org/releases/ffmpeg-5.1.tar.bz2 \
    | tar xj -C ffmpeg/ffmpeg_source --strip-components=1
# patch.sh 는 hevcdsp_template.c 를 찾지만 저장소에는 .cpp 로 있어 직접 복사한다.
# mathops.h 는 binutils 2.41 이상에서 어셈블 오류가 나므로 n5.1.11 파일로 바꾼다.
RUN set -e; P=ffmpeg/ffmpeg_patch; S=ffmpeg/ffmpeg_source; \
    cp $P/h264idct_template.c $P/hevcdec.c $P/hevcdec.h $P/hevc_refs.c $S/libavcodec/; \
    cp $P/hevcdsp_template.cpp $S/libavcodec/hevcdsp_template.c; \
    cp $P/yuv2rgb.c $S/libswscale/; \
    curl -fsSL -o $S/libavcodec/x86/mathops.h https://raw.githubusercontent.com/FFmpeg/FFmpeg/n5.1.11/libavcodec/x86/mathops.h
COPY cv_reader_fix.py /opt/cv_reader_fix.py
RUN python3 /opt/cv_reader_fix.py .
RUN set -e; ROOT=$PWD/ffmpeg; cd ffmpeg/ffmpeg_source; \
    ./configure --prefix=$ROOT/ffmpeg_install --enable-pic --disable-doc --disable-x86asm --disable-programs \
        --disable-autodetect --enable-zlib --extra-libs="-lpthread -lm"; \
    make -j6; make install
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir "setuptools<81" wheel pkgconfig "numpy==1.26.4" \
    && /opt/venv/bin/pip install --no-cache-dir --no-build-isolation --no-deps .

# ---------- 실행 환경 ----------
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive PATH=/opt/venv/bin:/opt/hm:$PATH PYTHONUNBUFFERED=1
# apt 의 ffmpeg 는 영상 변환·ffprobe·x265 비교용이다. 신호 추출은 cv_reader 에 정적으로 들어간 5.1 패치본이 한다.
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv ffmpeg zlib1g \
    && rm -rf /var/lib/apt/lists/*
COPY --from=cvreader /opt/venv /opt/venv
RUN pip install --no-cache-dir "numpy==1.26.4" "opencv-python-headless==4.10.0.84" flow-vis pillow matplotlib \
    && pip install --no-cache-dir torch==2.15.0 torchvision --index-url https://download.pytorch.org/whl/cpu
COPY --from=hm /out /opt/hm
WORKDIR /work
