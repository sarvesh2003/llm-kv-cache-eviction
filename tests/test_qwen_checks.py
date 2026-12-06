"""Qwen-specific checks (owner: Kavinn), B4.1. Tokenizer and config files only, no weights.

    python -m pytest tests/test_qwen_checks.py

Needs Prakash's src/prompts.py; skipped without it or without the Hugging Face files.
Prakash's round-trip test (tests/test_prompts.py) covers the Qwen tokenizers as well.
"""
import pytest

prompts = pytest.importorskip("src.prompts")
transformers = pytest.importorskip("transformers")

MODELS = ["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"]      # pod model, local test model
QWEN_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def _load(loader, name):
    try:
        return loader.from_pretrained(name)
    except Exception as e:                                   # offline
        pytest.skip(f"{name}: {type(e).__name__}: {str(e)[:120]}")


@pytest.fixture(scope="module", params=MODELS)
def model(request):
    return request.param


@pytest.fixture(scope="module")
def tok(model):
    return _load(transformers.AutoTokenizer, model)


def test_prefix_keeps_default_system_block(tok):
    pre, _ = prompts.template_parts(tok)
    assert pre.startswith(f"<|im_start|>system\n{QWEN_SYSTEM}<|im_end|>\n<|im_start|>user\n")
    assert pre.endswith(prompts.INSTRUCTION + "\n\n")


def test_suffix_ends_with_assistant_header(tok):
    _, post = prompts.template_parts(tok)
    assert post.startswith("<|im_end|>")
    assert post.endswith("<|im_start|>assistant\n")


def test_eos_includes_im_end(tok, model):
    eos = _load(transformers.GenerationConfig, model).eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    assert tok.convert_tokens_to_ids("<|im_end|>") in eos


def test_full_attention(model):
    # no sliding window: attention is full, so eviction means the same thing as for Llama
    assert _load(transformers.AutoConfig, model).use_sliding_window is False
