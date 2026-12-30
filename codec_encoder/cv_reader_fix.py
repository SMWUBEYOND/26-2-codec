"""cv_reader(OneVision-Encoder) HEVC 패치 수정 스크립트 (체크리스트 3번, 2026-12-16)

사용법: Compressed_Video_Reader 폴더를 넘긴다 (install.sh 로 FFmpeg 소스가 받아지고 패치가 복사된 뒤).
    python cv_reader_fix.py <OneVision-Encoder/llava_next/Compressed_Video_Reader>
고치는 파일: ffmpeg/ffmpeg_source/libavcodec/{hevcdec.c, hevcdec.h, hevc_refs.c}, src/cv_reader/h264_api.cpp
수정은 3단계이고 단계마다 표시(marker)가 있어, 이미 적용된 단계는 건너뛴다.
바꿀 위치를 정확히 1번씩 찾지 못하면 아무것도 쓰지 않고 멈춘다.

고치는 것 (근거는 README.md 5절)
1. MV가 다른 프레임에 붙는 문제
   원래: hevc_decode_frame 끝에서 s->ref(방금 디코딩한 픽처)의 MV를 rframe(출력 프레임)에 붙임.
   수정: ff_hevc_output_frame 에서 프레임을 내보낼 때 "그 프레임 자신"의 tab_mvf 로 MV를 붙인다.
         단, 아직 디코딩 전인 현재 픽처가 바로 출력되는 경우(B-프레임 없는 스트림)는
         디코딩이 끝난 뒤(hevc_decode_frame 끝) 붙인다.
2. residual 이 순수 잔차가 아닌 문제
   - 인트라 예측 함수를 "128로 채우기"로 바꾼다.
   - 인터/스킵 CU는 예측 직후 CU 영역을 128로 채운다.
     → 잔차가 코딩되지 않은 블록은 128, 코딩된 블록은 기존 패치대로 128 + 잔차.
   - 루프 필터(디블로킹, SAO)를 끈다: avctx->skip_loop_filter = AVDISCARD_ALL
     (FFmpeg 5.1 hevc_filter.c ff_hevc_hls_filter 가 이 값을 보고 두 필터를 모두 건너뜀)
   주의: 8비트 영상 기준 (기존 패치의 상수 128과 같음). PCM 블록은 손대지 않음.
3. (2단계) 참조 정보 내보내기
   디코더: AVMotionVector.flags ("Currently unused", libavutil/motion_vector.h) 에
           위 32비트 = 이 프레임의 POC, 아래 32비트 = 이 블록이 참조하는 프레임의 POC 를 넣는다.
           참조 POC 는 그 블록이 속한 CTB 의 참조 목록(rpl_tab -> refPicList[L].list[ref_idx]) 에서 읽는다.
   cv_reader (read_video_cb 경로만): 결과 dict 에 다음을 추가한다.
     "ref_idx" (H/4, W/4, 2) int32 : [L0, L1] 참조 목록 안 번호, 없으면 -1
     "ref_poc" (H/4, W/4, 2) int32 : [L0, L1] 참조 프레임 POC, ref_idx == -1 이면 의미 없음(0)
     "poc"     int 또는 None       : 이 프레임의 POC (MV side-data 가 없으면 None)
4. (3단계) MV 1/4 화소 정밀도
   원래 "motion_vector" 는 motion >> 2 (정수 화소, 내림)라 소수부가 버려진다. 비교를 위해 그대로 둔다.
   cv_reader (read_video_cb 경로, HEVC 만): 결과 dict 에 다음을 추가한다.
     "motion_vector_qpel" (H/4, W/4, 4) int32 : [L0_x, L0_y, L1_x, L1_y], 1/4 화소 단위 원래 값.
     참조가 없는 방향은 0 이므로 유효 여부는 ref_idx != -1 로 판단한다. 화소 단위 = 값 / 4.
"""
import sys
from pathlib import Path

MARK = "cvr_fix_2026_12_16"

HELPERS = r"""
/* ---- %s: cv_reader residual/MV fix ---- */
static void cvr_fill_plane(HEVCContext *s, int c_idx, int x, int y, int w, int h)
{
    const int ps = s->ps.sps->pixel_shift;
    const ptrdiff_t stride = s->frame->linesize[c_idx];
    uint8_t *dst = s->frame->data[c_idx] + y * stride + (x << ps);
    int i, j;
    for (j = 0; j < h; j++) {
        if (ps) {
            uint16_t *d = (uint16_t *)(dst + j * stride);
            for (i = 0; i < w; i++)
                d[i] = 128;
        } else {
            memset(dst + j * stride, 128, w);
        }
    }
}

static void cvr_fill128(HEVCContext *s, int x0, int y0, int w, int h)
{
    const HEVCSPS *sps = s->ps.sps;
    const int nc = sps->chroma_format_idc ? 3 : 1;
    int c;
    for (c = 0; c < nc; c++)
        cvr_fill_plane(s, c, x0 >> sps->hshift[c], y0 >> sps->vshift[c],
                       w >> sps->hshift[c], h >> sps->vshift[c]);
}

#define CVR_INTRA(LOG2)                                                          \
static void cvr_intra_ ## LOG2(struct HEVCContext *s, int x0, int y0, int c_idx) \
{                                                                                \
    cvr_fill_plane(s, c_idx, x0 >> s->ps.sps->hshift[c_idx],                     \
                   y0 >> s->ps.sps->vshift[c_idx], 1 << LOG2, 1 << LOG2);        \
}
CVR_INTRA(2)
CVR_INTRA(3)
CVR_INTRA(4)
CVR_INTRA(5)
/* ---- end %s ---- */
""" % (MARK, MARK)

# (파일, 찾을 문자열, 바꿀 문자열) — 찾을 문자열은 정확히 1번 나와야 한다.
EDITS = {
    "hevcdec.h": [
        ("} HEVCContext;",
         "    int cvr_mv_pending; /* %s */\n} HEVCContext;" % MARK),
        ("int ff_hevc_output_frame(HEVCContext *s, AVFrame *frame, int flush);",
         "int ff_hevc_output_frame(HEVCContext *s, AVFrame *frame, int flush);\n"
         "void ff_hevc_cvr_export_mvs(HEVCContext *s, HEVCFrame *hf, AVFrame *frame); /* %s */" % MARK),
    ],
    "hevc_refs.c": [
        ("            ret = av_frame_ref(out, frame->needs_fg ? frame->frame_grain : frame->frame);\n",
         "            ret = av_frame_ref(out, frame->needs_fg ? frame->frame_grain : frame->frame);\n"
         "            /* %s: attach the output frame's own MVs (before unref frees tab_mvf) */\n"
         "            if (ret >= 0 && (s->avctx->export_side_data & AV_CODEC_EXPORT_DATA_MVS)) {\n"
         "                if (frame == s->ref && !flush)\n"
         "                    s->cvr_mv_pending = 1; /* not decoded yet: export after decoding */\n"
         "                else\n"
         "                    ff_hevc_cvr_export_mvs(s, frame, out);\n"
         "            }\n" % MARK),
    ],
    "hevcdec.c": [
        # 1) 도움 함수 (마지막 #include 뒤)
        ('#include "threadframe.h"\n',
         '#include "threadframe.h"\n' + HELPERS),
        # 2) 인트라 예측을 128 채우기로 교체
        ("    ff_hevc_pred_init(&s->hpc,     sps->bit_depth);\n",
         "    ff_hevc_pred_init(&s->hpc,     sps->bit_depth);\n"
         "    /* %s: intra prediction -> fill 128 */\n"
         "    s->hpc.intra_pred[0] = cvr_intra_2;\n"
         "    s->hpc.intra_pred[1] = cvr_intra_3;\n"
         "    s->hpc.intra_pred[2] = cvr_intra_4;\n"
         "    s->hpc.intra_pred[3] = cvr_intra_5;\n" % MARK),
        # 3) 스킵 CU: 예측 직후 128
        ("        hls_prediction_unit(s, x0, y0, cb_size, cb_size, log2_cb_size, 0, idx);\n"
         "        intra_prediction_unit_default_value(s, x0, y0, log2_cb_size);\n"
         "\n"
         "        if (!s->sh.disable_deblocking_filter_flag)\n",
         "        hls_prediction_unit(s, x0, y0, cb_size, cb_size, log2_cb_size, 0, idx);\n"
         "        intra_prediction_unit_default_value(s, x0, y0, log2_cb_size);\n"
         "        cvr_fill128(s, x0, y0, cb_size, cb_size); /* %s */\n"
         "\n"
         "        if (!s->sh.disable_deblocking_filter_flag)\n" % MARK),
        # 4) 인터 CU: 예측 뒤, 잔차 전에 128
        ("        if (!pcm_flag) {\n"
         "            int rqt_root_cbf = 1;\n",
         "        if (!pcm_flag) {\n"
         "            int rqt_root_cbf = 1;\n"
         "            if (lc->cu.pred_mode != MODE_INTRA)\n"
         "                cvr_fill128(s, x0, y0, cb_size, cb_size); /* %s */\n" % MARK),
        # 5) MV 내보내기 함수: 지정한 프레임의 tab_mvf 를 읽도록
        ("static void hevc_export_mvs_side_data(HEVCContext *s, AVFrame *frame)\n",
         "void ff_hevc_cvr_export_mvs(HEVCContext *s, HEVCFrame *hf, AVFrame *frame) /* %s */\n" % MARK),
        ("    if (!s || !s->ref)\n        return;\n",
         "    if (!s || !hf)\n        return;\n"),
        ("\n    tab_mvf = s->ref->tab_mvf;\n",
         "\n    tab_mvf = hf->tab_mvf;\n"),
        # 6) 디코딩 시작: 루프 필터 끄기, 대기 플래그 초기화
        ("    HEVCContext *s = avctx->priv_data;\n"
         "\n"
         "    if (!avpkt->size) {\n"
         "        ret = ff_hevc_output_frame(s, rframe, 1);\n",
         "    HEVCContext *s = avctx->priv_data;\n"
         "\n"
         "    avctx->skip_loop_filter = AVDISCARD_ALL; /* %s: no deblocking/SAO */\n"
         "    s->cvr_mv_pending = 0;\n"
         "\n"
         "    if (!avpkt->size) {\n"
         "        ret = ff_hevc_output_frame(s, rframe, 1);\n" % MARK),
        # 7) 디코딩 끝: 현재 픽처가 바로 출력된 경우에만 여기서 붙인다
        ("    if (*got_output &&\n"
         "            (avctx->export_side_data & AV_CODEC_EXPORT_DATA_MVS)) {\n"
         "            hevc_export_mvs_side_data(s, rframe);\n"
         "        }\n",
         "    if (*got_output && s->cvr_mv_pending &&\n"
         "            (avctx->export_side_data & AV_CODEC_EXPORT_DATA_MVS)) {\n"
         "            ff_hevc_cvr_export_mvs(s, s->ref, rframe); /* %s */\n"
         "        }\n"
         "    s->cvr_mv_pending = 0;\n" % MARK),
    ],
}

MARK2 = "cvr_fix2_2026_12_16"

REF_HELPER = r"""
/* ---- %s: reference info for MV export ---- */
static const RefPicList *cvr_ref_list(HEVCContext *s, HEVCFrame *hf, int x0, int y0)
{
    const HEVCSPS *sps = s->ps.sps;
    const HEVCPPS *pps = s->ps.pps;
    int ctb;
    if (!sps || !pps || !hf->rpl_tab)
        return NULL;
    ctb = pps->ctb_addr_rs_to_ts[(y0 >> sps->log2_ctb_size) * sps->ctb_width +
                                 (x0 >> sps->log2_ctb_size)];
    if (!hf->rpl_tab[ctb])
        return NULL;
    return hf->rpl_tab[ctb]->refPicList;
}

static uint64_t cvr_ref_poc_bits(const RefPicList *rpl, int li, int idx)
{
    if (!rpl || idx < 0 || idx >= rpl[li].nb_refs)
        return 0;
    return (uint32_t)rpl[li].list[idx];
}
/* ---- end %s ---- */
""" % (MARK2, MARK2)

EDITS2 = {
    "ffmpeg/ffmpeg_source/libavcodec/hevcdec.c": [
        ("/* ---- end %s ---- */\n" % MARK,
         "/* ---- end %s ---- */\n" % MARK + REF_HELPER),
        ("            const int dst_y = y_pu * min_pu_size;\n",
         "            const int dst_y = y_pu * min_pu_size;\n"
         "            const RefPicList *rpl = cvr_ref_list(s, hf, dst_x, dst_y); /* %s */\n" % MARK2),
        ("                    dst->source   = src->ref_idx[0];      // L0: 0..15\n",
         "                    dst->source   = src->ref_idx[0];      // L0: 0..15\n"
         "                    dst->flags   |= cvr_ref_poc_bits(rpl, 0, src->ref_idx[0]); /* %s */\n" % MARK2),
        ("                    dst->source   = src->ref_idx[1] + 16; // L1: 16..31 (use +16 to distinguish)\n",
         "                    dst->source   = src->ref_idx[1] + 16; // L1: 16..31 (use +16 to distinguish)\n"
         "                    dst->flags   |= cvr_ref_poc_bits(rpl, 1, src->ref_idx[1]); /* %s */\n" % MARK2),
        # 두 슬롯(L0, L1) 모두: 위 32비트에 이 프레임 POC
        ("ALL:                memset(dst, 0, sizeof(*dst));\n",
         "                memset(dst, 0, sizeof(*dst));\n"
         "                dst->flags = (uint64_t)(uint32_t)hf->poc << 32; /* %s */\n" % MARK2),
    ],
    "src/cv_reader/h264_api.cpp": [
        # read_video_cb 경로(들여쓰기 8칸)의 MV 배열 옆에 참조 배열 추가
        ("\n        PyArrayObject *mv_arr = reinterpret_cast<PyArrayObject *>(mv_obj);\n",
         "\n        PyArrayObject *mv_arr = reinterpret_cast<PyArrayObject *>(mv_obj);\n"
         "        // %s: reference info (HEVC)\n"
         "        npy_intp ref_dims[3] = {height / 4, width / 4, 2};\n"
         "        PyObject *ref_idx_obj = PyArray_ZEROS(3, ref_dims, NPY_INT32, 0);\n"
         "        PyArrayObject *ref_idx_arr = reinterpret_cast<PyArrayObject *>(ref_idx_obj);\n"
         "        std::memset(PyArray_DATA(ref_idx_arr), 0xFF, PyArray_NBYTES(ref_idx_arr)); // -1\n"
         "        PyObject *ref_poc_obj = PyArray_ZEROS(3, ref_dims, NPY_INT32, 0);\n"
         "        PyArrayObject *ref_poc_arr = reinterpret_cast<PyArrayObject *>(ref_poc_obj);\n"
         "        bool has_poc = false;\n"
         "        int32_t frame_poc = 0;\n" % MARK2),
        ("\n            if (dec_ctx->codec_id == AV_CODEC_ID_HEVC) {\n"
         "                for (int i = 0; i < nb_mvs; i++) {\n",
         "\n            if (dec_ctx->codec_id == AV_CODEC_ID_HEVC) {\n"
         "                if (nb_mvs > 0) { // %s: frame POC in upper 32 bits\n"
         "                    has_poc = true;\n"
         "                    frame_poc = (int32_t)(uint32_t)(mvs[0].flags >> 32);\n"
         "                }\n"
         "                for (int i = 0; i < nb_mvs; i++) {\n" % MARK2),
        ("\n                        if (mv->source < 0) {\n"
         "                            continue;\n"
         "                        } else if (mv->source >= 16) {\n",
         "\n                        if (mv->source < 0) {\n"
         "                            continue;\n"
         "                        }\n"
         "                        { // %s\n"
         "                            int li = mv->source >= 16 ? 1 : 0;\n"
         "                            *reinterpret_cast<int32_t *>(PyArray_GETPTR3(ref_idx_arr, p_dst_y, p_dst_x, li)) = mv->source - 16 * li;\n"
         "                            *reinterpret_cast<int32_t *>(PyArray_GETPTR3(ref_poc_arr, p_dst_y, p_dst_x, li)) =\n"
         "                                (int32_t)(uint32_t)(mv->flags & 0xffffffffULL);\n"
         "                        }\n"
         "                        if (mv->source >= 16) {\n" % MARK2),
        ("\n        PyDict_SetItemString(result, \"motion_vector\", mv_obj);\n"
         "        Py_DECREF(mv_obj);\n",
         "\n        PyDict_SetItemString(result, \"motion_vector\", mv_obj);\n"
         "        Py_DECREF(mv_obj);\n"
         "        // %s\n"
         "        PyDict_SetItemString(result, \"ref_idx\", ref_idx_obj);\n"
         "        Py_DECREF(ref_idx_obj);\n"
         "        PyDict_SetItemString(result, \"ref_poc\", ref_poc_obj);\n"
         "        Py_DECREF(ref_poc_obj);\n"
         "        if (has_poc) {\n"
         "            PyObject *py_poc = PyLong_FromLong(frame_poc);\n"
         "            PyDict_SetItemString(result, \"poc\", py_poc);\n"
         "            Py_DECREF(py_poc);\n"
         "        } else {\n"
         "            PyDict_SetItemString(result, \"poc\", Py_None);\n"
         "        }\n" % MARK2),
    ],
}

MARK3 = "cvr_fix3_2026_12_31"

EDITS3 = {
    "src/cv_reader/h264_api.cpp": [
        ("        int32_t frame_poc = 0;\n",
         "        int32_t frame_poc = 0;\n"
         "        // %s: quarter-pel MVs (HEVC)\n"
         "        npy_intp qpel_dims[3] = {height / 4, width / 4, 4};\n"
         "        PyObject *qpel_obj = PyArray_ZEROS(3, qpel_dims, NPY_INT32, 0);\n"
         "        PyArrayObject *qpel_arr = reinterpret_cast<PyArrayObject *>(qpel_obj);\n" % MARK3),
        ("                                (int32_t)(uint32_t)(mv->flags & 0xffffffffULL);\n",
         "                                (int32_t)(uint32_t)(mv->flags & 0xffffffffULL);\n"
         "                            // %s\n"
         "                            *reinterpret_cast<int32_t *>(PyArray_GETPTR3(qpel_arr, p_dst_y, p_dst_x, 2 * li)) = mv->motion_x;\n"
         "                            *reinterpret_cast<int32_t *>(PyArray_GETPTR3(qpel_arr, p_dst_y, p_dst_x, 2 * li + 1)) = mv->motion_y;\n" % MARK3),
        ("        PyDict_SetItemString(result, \"ref_idx\", ref_idx_obj);\n",
         "        // %s\n"
         "        PyDict_SetItemString(result, \"motion_vector_qpel\", qpel_obj);\n"
         "        Py_DECREF(qpel_obj);\n"
         "        PyDict_SetItemString(result, \"ref_idx\", ref_idx_obj);\n" % MARK3),
    ],
}

STAGES = [
    (MARK, {"ffmpeg/ffmpeg_source/libavcodec/" + k: v for k, v in EDITS.items()}),
    (MARK2, EDITS2),
    (MARK3, EDITS3),
]


def apply_edits(text, edits, name):
    for old, new in edits:
        replace_all = old.startswith("ALL:")
        if replace_all:
            old = old[4:]
        n = text.count(old)
        want = 2 if replace_all else 1   # ALL: = 정확히 2곳 (L0 슬롯, L1 슬롯)
        if n != want:
            sys.exit(f"[중지] {name}: 바꿀 위치가 {n}번 나옴 ({want}번이어야 함):\n{old}")
        text = text.replace(old, new) if replace_all else text.replace(old, new, 1)
    return text


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    root = Path(sys.argv[1])
    texts, crlfs = {}, {}
    for mark, files in STAGES:
        for rel, edits in files.items():
            path = root / rel
            if path not in texts:
                raw = path.read_bytes().decode("utf-8")
                crlfs[path] = "\r\n" in raw
                texts[path] = raw.replace("\r\n", "\n")
            if mark in texts[path]:
                print(f"[skip] {rel}: {mark} 이미 적용됨")
                continue
            texts[path] = apply_edits(texts[path], edits, rel)
            print(f"[ok]   {rel}: {mark}")
    for path, text in texts.items():
        out = text.replace("\n", "\r\n") if crlfs[path] else text
        if out.encode("utf-8") != path.read_bytes():
            path.write_bytes(out.encode("utf-8"))


if __name__ == "__main__":
    main()
