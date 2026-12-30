"""체크리스트 5번: Qwen3-VL-2B 실제 로드 + 모듈 떼오기 + Δ-토큰 끼워 넣기 시험 (Kaggle GPU용)

사용법 (GPU 노트북, 인터넷 켜기):
    python check_qwen3vl.py
같은 폴더에 cope_delta_encoder.py 가 있으면 6단계에서 실제 Δ-Encoder 출력을 쓴다.

단계 (QWEN3VL_SPEC.md 의 문서 확인 내용을 실행으로 검증)
 1. 환경: torch / transformers 버전, GPU
 2. 로드: Qwen3VLForConditionalGeneration (fp16, T4·3060 기준)
 3. 설정값 대조: config.json 값 (hidden 2048, out_hidden 2048, depth 24, deepstack [5,11,17] ...)
 4. 모듈 위치: 비전 인코더 / LLM / lm_head 를 찾아 파라미터 수 출력 (= "떼오기" 경로)
 5. 비전 인코더 단독: 가짜 패치 입력 → 비디오 토큰 / DeepStack 특징 shape
 6. LLM 단독 + Δ-토큰 끼워 넣기: 텍스트 임베딩 사이에 Δ-토큰 8개를 넣고 LLM 통과
 7. (선택) 프로세서 경로: 실제 프레임 → 비디오 토큰 수 = 비전 출력 수 인지 확인
결과 요약은 qwen3vl_report.json 으로 저장된다.
"""
import json
import os
import sys
import time

import numpy as np
import torch

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"

# QWEN3VL_SPEC.md 1절 (Qwen/Qwen3-VL-2B-Instruct config.json 원문 값)
EXPECTED = {
    "text_config.hidden_size": 2048,
    "text_config.num_hidden_layers": 28,
    "text_config.num_attention_heads": 16,
    "text_config.num_key_value_heads": 8,
    "vision_config.hidden_size": 1024,
    "vision_config.out_hidden_size": 2048,
    "vision_config.depth": 24,
    "vision_config.patch_size": 16,
    "vision_config.spatial_merge_size": 2,
    "vision_config.temporal_patch_size": 2,
    "vision_config.deepstack_visual_indexes": [5, 11, 17],
    "video_token_id": 151656,
}

report = {}


def section(title):
    print(f"\n===== {title} =====", flush=True)


def get_attr_path(obj, path):
    for p in path.split("."):
        obj = getattr(obj, p)
    return obj


def find_module(model, candidates):
    for path in candidates:
        try:
            return path, get_attr_path(model, path)
        except AttributeError:
            continue
    return None, None


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def stats(name, t):
    t = t.float()
    print(f"  {name:<28} shape={tuple(t.shape)}  mean|x|={t.abs().mean().item():.4f}  "
          f"norm/token={t.norm(dim=-1).mean().item():.2f}  nan={bool(torch.isnan(t).any())}")


def main():
    # ---------------------------------------------------------------- 1
    section("1) 환경")
    import transformers
    print("torch", torch.__version__, "| transformers", transformers.__version__)
    if not torch.cuda.is_available():
        sys.exit("GPU가 없다. Kaggle 설정에서 Accelerator를 GPU로 바꾼다.")
    gpu = torch.cuda.get_device_name(0)
    print("GPU", gpu, f"| 메모리 {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
    report["env"] = {"torch": torch.__version__, "transformers": transformers.__version__, "gpu": gpu}
    try:
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    except ImportError:
        sys.exit("이 transformers 에는 Qwen3-VL 이 없다 (config.json: 4.57.0.dev0 이상 필요).\n"
                 "  pip install -U transformers  후 다시 실행")

    # ---------------------------------------------------------------- 2
    section("2) 로드 (fp16)")
    t0 = time.time()
    try:
        model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.float16)
    except TypeError:  # 예전 버전은 torch_dtype
        model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.float16)
    model = model.to("cuda").eval()
    print(f"로드 {time.time() - t0:.0f}s | 전체 파라미터 {n_params(model) / 1e9:.3f}B "
          f"| GPU 사용 {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    report["total_params"] = n_params(model)

    # ---------------------------------------------------------------- 3
    section("3) 설정값 대조 (QWEN3VL_SPEC.md 1절)")
    cfg = model.config
    cmp = {}
    for key, exp in EXPECTED.items():
        try:
            got = get_attr_path(cfg, key)
        except AttributeError:
            got = "(없음)"
        if isinstance(got, tuple):
            got = list(got)
        ok = got == exp
        cmp[key] = {"expected": exp, "got": got, "ok": ok}
        print(f"  {'OK ' if ok else 'XX '} {key} = {got} (기대 {exp})")
    report["config_check"] = cmp

    # ---------------------------------------------------------------- 4
    section("4) 모듈 위치 (떼오기 경로)")
    for name, child in model.named_children():
        print(f"  model.{name}: {type(child).__name__} {n_params(child) / 1e6:.1f}M")
        for n2, c2 in child.named_children():
            print(f"    model.{name}.{n2}: {type(c2).__name__} {n_params(c2) / 1e6:.1f}M")
    vpath, visual = find_module(model, ["model.visual", "visual"])
    lpath, llm = find_module(model, ["model.language_model", "language_model"])
    hpath, lm_head = find_module(model, ["lm_head"])
    print(f"  → 비전 인코더 : model.{vpath}  ({type(visual).__name__}, {n_params(visual) / 1e6:.1f}M)")
    print(f"  → LLM        : model.{lpath}  ({type(llm).__name__}, {n_params(llm) / 1e6:.1f}M)")
    print(f"  → lm_head    : model.{hpath}  (tie_word_embeddings={getattr(cfg, 'tie_word_embeddings', None)})")
    for sub in ["merger", "deepstack_merger_list", "patch_embed", "blocks"]:
        if hasattr(visual, sub):
            m = getattr(visual, sub)
            extra = f", 개수 {len(m)}" if isinstance(m, torch.nn.ModuleList) else ""
            print(f"     visual.{sub}: {type(m).__name__} {n_params(m) / 1e6:.2f}M{extra}")
    report["modules"] = {"visual": vpath, "visual_params": n_params(visual),
                         "language_model": lpath, "language_model_params": n_params(llm)}

    # ---------------------------------------------------------------- 5
    section("5) 비전 인코더 단독: 프레임 4장 224×224 → grid (2, 14, 14)")
    vc = cfg.vision_config
    T, H, W = 4, 224, 224
    grid = torch.tensor([[T // vc.temporal_patch_size, H // vc.patch_size, W // vc.patch_size]], device="cuda")
    n_patch = int(grid.prod())
    patch_dim = vc.in_channels * vc.temporal_patch_size * vc.patch_size ** 2  # PatchEmbed: view(-1, C, T, P, P)
    pv = torch.randn(n_patch, patch_dim, device="cuda", dtype=torch.float16)
    print(f"  입력 패치 {tuple(pv.shape)}  (패치 수 = {n_patch}, 패치 크기 = 3×2×16×16 = {patch_dim})")
    with torch.no_grad():
        out = visual(pv, grid_thw=grid)
    if isinstance(out, (tuple, list)):          # 예전 버전: (merged, deepstack_list)
        merged, deep = out[0], out[1]
        print("  반환 형식: tuple")
    else:                                         # 새 버전: BaseModelOutputWithDeepstackFeatures
        merged = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state
        deep = out.deepstack_features
        print(f"  반환 형식: {type(out).__name__} (last_hidden_state {tuple(out.last_hidden_state.shape)})")
    exp_tokens = n_patch // vc.spatial_merge_size ** 2
    stats("비디오 토큰 (merger 출력)", merged)
    print(f"  기대: ({exp_tokens}, {vc.out_hidden_size}) = 시간 묶음 2개 × 49토큰")
    for i, d in enumerate(deep):
        stats(f"DeepStack[{i}] (블록 {vc.deepstack_visual_indexes[i]})", d)
    report["vision"] = {"merged_shape": list(merged.shape), "expected": [exp_tokens, vc.out_hidden_size],
                        "deepstack_shapes": [list(d.shape) for d in deep]}

    # ---------------------------------------------------------------- 6
    section("6) LLM 단독 + Δ-토큰 8개 끼워 넣기")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from cope_delta_encoder import DeltaEncoder, config_qwen3vl_2b
        enc = DeltaEncoder(config_qwen3vl_2b()).to("cuda").eval()
        mv = torch.randn(1, 4, 224, 224, device="cuda")
        res = torch.randn(1, 1, 224, 224, device="cuda")
        with torch.no_grad():
            delta = enc(mv, res).half()
        print(f"  Δ-Encoder (config_qwen3vl_2b) 출력 {tuple(delta.shape)}, 파라미터 {n_params(enc) / 1e6:.2f}M")
    except ImportError:
        delta = torch.randn(1, 8, cfg.text_config.hidden_size, device="cuda", dtype=torch.float16)
        print("  cope_delta_encoder.py 없음 → 무작위 Δ-토큰 (1, 8, 2048) 사용")
    tok = AutoProcessor.from_pretrained(MODEL_ID).tokenizer
    ids_a = tok("Describe the motion in this video:", return_tensors="pt").input_ids.cuda()
    ids_b = tok(" Answer:", return_tensors="pt").input_ids.cuda()
    emb = llm.get_input_embeddings()
    with torch.no_grad():
        e_a, e_b = emb(ids_a), emb(ids_b)
        x = torch.cat([e_a, delta, e_b], dim=1)          # [텍스트][Δ 8개][텍스트]
        torch.cuda.reset_peak_memory_stats()
        h = llm(inputs_embeds=x).last_hidden_state
        logits = lm_head(h)
    stats("텍스트 임베딩", e_a[0])
    stats("Δ-토큰 (학습 전)", delta[0])
    stats("비디오 토큰 (5단계)", merged)
    print(f"  LLM 입력 {tuple(x.shape)} → 출력 {tuple(h.shape)} → logits {tuple(logits.shape)}")
    print(f"  NaN: hidden={bool(torch.isnan(h).any())}, logits={bool(torch.isnan(logits).any())}")
    print(f"  최대 GPU 메모리 {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    report["llm"] = {"input": list(x.shape), "hidden": list(h.shape), "logits": list(logits.shape),
                     "nan": bool(torch.isnan(h).any()),
                     "norm_text": e_a.float().norm(dim=-1).mean().item(),
                     "norm_delta": delta.float().norm(dim=-1).mean().item(),
                     "norm_video": merged.float().norm(dim=-1).mean().item()}

    # ---------------------------------------------------------------- 7
    section("7) (선택) 프로세서 경로: 실제 프레임 → 비디오 토큰 자리 수 확인")
    try:
        proc = AutoProcessor.from_pretrained(MODEL_ID)
        frames = (np.random.rand(4, 224, 224, 3) * 255).astype(np.uint8)
        messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "Describe."}]}]
        text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text], videos=[frames], return_tensors="pt")
        n_video_tok = int((inputs["input_ids"] == cfg.video_token_id).sum())
        print(f"  video_grid_thw {inputs['video_grid_thw'].tolist()} | pixel_values_videos "
              f"{tuple(inputs['pixel_values_videos'].shape)} | <|video_pad|> 토큰 {n_video_tok}개")
        inputs = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in inputs.items()}
        with torch.no_grad():
            o = model(**inputs)
        print(f"  전체 forward 성공: logits {tuple(o.logits.shape)}")
        report["processor"] = {"video_grid_thw": inputs["video_grid_thw"].tolist(), "video_tokens": n_video_tok}
    except Exception as e:  # 버전마다 프로세서 인자가 달라 실패할 수 있음 → 기록만
        print(f"  실패 (기록만 하고 넘어감): {type(e).__name__}: {e}")
        report["processor"] = {"error": f"{type(e).__name__}: {e}"}

    json.dump(report, open("qwen3vl_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2,
              default=str)
    print("\nqwen3vl_report.json 저장 완료")


if __name__ == "__main__":
    main()
