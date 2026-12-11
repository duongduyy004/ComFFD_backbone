"""Kiểm tokenizer/processor THẬT của các checkpoint Qwen3 dùng trong CompFFD (cần mạng, không tải weight).

Chạy: `$env:COMPFFD_NET=1; .venv\\Scripts\\python -m pytest tests/test_qwen_real_assets.py -v -s`.
Mặc định skip. Tên repo đã xác nhận tồn tại trên Hub ngày 11/12/2026 (HfApi.list_models, author=Qwen).
"""
from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("COMPFFD_NET") != "1", reason="cần mạng: đặt COMPFFD_NET=1")

QWEN_REPOS = {
    "qwen3vl_4b": "Qwen/Qwen3-VL-4B-Instruct",
    "qwen3vl_2b": "Qwen/Qwen3-VL-2B-Instruct",
    "qwen35_4b": "Qwen/Qwen3.5-4B",
    "qwen3_4b_text": "Qwen/Qwen3-4B-Instruct-2507",
}
VL_KEYS = ("qwen3vl_4b", "qwen3vl_2b", "qwen35_4b")


@pytest.fixture(scope="module", params=sorted(QWEN_REPOS))
def repo(request):
    return request.param, QWEN_REPOS[request.param]


def test_tokenizer_template_and_warmup_roundtrip(repo):
    from transformers import AutoTokenizer

    from mllm.backbones import detect_chat_template
    from mllm.data import build_warmup_target
    from mllm.rewards import parse_response

    key, name = repo
    tok = AutoTokenizer.from_pretrained(name)
    assert detect_chat_template(tok) == "qwen"
    think_id = tok.convert_tokens_to_ids("<think>")
    added = {t.content: t.special for t in tok.added_tokens_decoder.values()}
    print(f"\n[{key}] im_end={tok.convert_tokens_to_ids('<|im_end|>')} think_id={think_id} "
          f"think_special={added.get('<think>')} len={len(tok)}")
    for target in (build_warmup_target(0, "real", "[]"), build_warmup_target(1, "rep", "[eyes, mouth]", "Deepfakes")):
        ids = tok.encode(target, add_special_tokens=False)
        text = tok.batch_decode([ids], skip_special_tokens=True)[0]
        assert parse_response(text).valid_format, f"[{key}] decode mất định dạng: {text!r}"


@pytest.mark.parametrize("key", VL_KEYS)
def test_processor_norm_and_patch(key):
    import json

    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(QWEN_REPOS[key], "preprocessor_config.json"), encoding="utf-8") as f:
        ip = json.load(f)
    print(f"\n[{key}] mean={ip.get('image_mean')} std={ip.get('image_std')} patch={ip.get('patch_size')} "
          f"merge={ip.get('merge_size')} tps={ip.get('temporal_patch_size')}")
    assert list(ip["image_mean"]) == [0.5] * 3 and list(ip["image_std"]) == [0.5] * 3
    assert ip["patch_size"] == 16 and ip["merge_size"] == 2
