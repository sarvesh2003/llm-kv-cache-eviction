"""Template round-trip test for src/prompts.py (owner: Prakash). B4.2.

python -m pytest tests/test_prompts.py -s
Downloads tokenizer files only. Llama 3.1 is gated: it is skipped if this machine has no access.
"""
import pytest

from src.prompts import (IDK_STRING, assemble, closed_book_ids, full_text, template_parts,
                         tokenize_record)

# unsloth/... is an ungated copy of the Llama 3.1 tokenizer with Meta's chat template
# (default system block). NousResearch's copy has a different template: don't use it for prompts.
TOKENIZERS = ["meta-llama/Llama-3.1-8B-Instruct", "unsloth/Llama-3.1-8B-Instruct",
              "Qwen/Qwen2.5-7B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct",
              "Qwen/Qwen2.5-0.5B-Instruct"]

REC = {"qid": "2hop__toy", "question": "Who founded the company that makes the Model S ( car ) ?",
       "answer": "Elon Musk",
       "paragraphs": {r: {"title": f"Title {r} é", "text": f"Text of paragraph {r}. It has two sentences — with unicode."}
                      for r in ["F1", "F2", "F3", "C", "DB", "E", "B", "F4", "F5", "F6"]},
       "layouts": {"aft": ["F1", "F2", "F3", "C", "DB", "E", "B", "F4", "F5", "F6"],
                   "bef": ["F1", "F2", "F3", "C", "B", "E", "DB", "F4", "F5", "F6"],
                   "last": ["F1", "F2", "F3", "C", "DB", "B", "F4", "F5", "F6", "E"]}}


@pytest.fixture(scope="module", params=TOKENIZERS)
def tok(request):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(request.param)
    except Exception as e:                                   # gated / offline
        pytest.skip(f"{request.param}: {type(e).__name__}: {str(e)[:120]}")


@pytest.mark.parametrize("order", ["aft", "bef", "last"])
def test_round_trip(tok, order):
    T = tokenize_record(REC, tok)
    ids, spans = assemble(T["prefix"], T["paras"], REC["layouts"][order])
    # Llama's decode() drops spaces before punctuation by default; compare raw text
    assert tok.decode(ids + T["suffix"], clean_up_tokenization_spaces=False) == full_text(REC, tok, order)
    # spans are contiguous, in layout order, and cover exactly each paragraph's tokens
    pos = len(T["prefix"])
    for r in REC["layouts"][order]:
        assert spans[r] == (pos, pos + len(T["paras"][r]))
        assert ids[spans[r][0]:spans[r][1]] == T["paras"][r]
        pos = spans[r][1]
    # segment tokens are identical in every layout
    other = assemble(T["prefix"], T["paras"], REC["layouts"]["aft"])[0]
    assert sorted(ids) == sorted(other)


def test_special_tokens(tok):
    T = tokenize_record(REC, tok)
    pre, post = template_parts(tok)
    name = tok.name_or_path
    if "Llama-3.1" in name:
        assert T["prefix"].count(tok.convert_tokens_to_ids("<|begin_of_text|>")) == 1
        assert T["prefix"][0] == tok.convert_tokens_to_ids("<|begin_of_text|>")
        assert post.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")
    if "Qwen" in name:
        assert pre.startswith("<|im_start|>system\n")
        assert post.endswith("<|im_start|>assistant\n")
    assert tok.decode(T["idk"]) == IDK_STRING
    assert tok.decode(T["gold"]) == REC["answer"]


def test_closed_book(tok):
    ids = closed_book_ids(tok, REC["question"])
    assert isinstance(ids, list) and all(isinstance(i, int) for i in ids)
    assert REC["question"] in tok.decode(ids, clean_up_tokenization_spaces=False)


def test_separate_vs_joint_tokenization(tok):
    """Informational: how often separate segment tokenization equals one-shot tokenization."""
    T = tokenize_record(REC, tok)
    ids = assemble(T["prefix"], T["paras"], REC["layouts"]["aft"])[0] + T["suffix"]
    joint = tok(full_text(REC, tok, "aft"), add_special_tokens=False).input_ids
    print(f"\n{tok.name_or_path}: separate == joint tokenization: {ids == joint} "
          f"({len(ids)} vs {len(joint)} tokens)")
