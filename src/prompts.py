"""Prompt templates and segment tokenization (owner: Prakash). Frozen at H3.

Every segment (prefix, each paragraph, suffix) is tokenized separately and the
token lists are concatenated, so a retained paragraph has identical tokens in
every condition (Part A, A4).
"""

INSTRUCTION = ("Read the passages below and answer the question that follows. "
               "Use only information stated in the passages. If the passages do not "
               "contain the answer, reply exactly: I don't know")
PARA_FMT = "Title: {title}\n{text}\n\n"
QUESTION_FMT = ("Question: {question}\nReply with only the short answer, or exactly "
                "\"I don't know\" if the passages do not contain it.")
CLOSED_BOOK_FMT = ("Answer the question with a short phrase. If you are not sure, "
                   "give your best guess.\n\nQuestion: {question}")
IDK_STRING = "I don't know"

_CTX, _Q = "@@CTX@@", "@@Q@@"


def template_parts(tok):
    """Exact chat-template text before and after the user-content slot.

    Renders the model's own chat template (default system block kept) around two
    sentinels and splits on them. `pre` ends with INSTRUCTION + "\\n\\n"; `post` is
    end-of-user + assistant header.
    """
    msgs = [{"role": "user", "content": INSTRUCTION + "\n\n" + _CTX + _Q}]
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    assert s.count(_CTX) == 1 and s.count(_Q) == 1, "chat template altered the sentinels"
    pre, rest = s.split(_CTX)
    mid, post = rest.split(_Q)
    assert mid == ""
    return pre, post


def _enc(tok, s):
    return tok(s, add_special_tokens=False).input_ids


def para_text(p):
    return PARA_FMT.format(title=p["title"], text=p["text"])


def question_text(question):
    return QUESTION_FMT.format(question=question)


def tokenize_record(rec, tok):
    """Token ids for every segment of one record.

    Returns {"prefix", "paras": {role: ids}, "suffix", "gold", "idk"}.
    `suffix` is appended only after removal (A4).
    """
    pre, post = template_parts(tok)
    return {"prefix": _enc(tok, pre),
            "paras": {r: _enc(tok, para_text(p)) for r, p in rec["paragraphs"].items()},
            "suffix": _enc(tok, question_text(rec["question"]) + post),
            "gold": _enc(tok, rec["answer"]),
            "idk": _enc(tok, IDK_STRING)}


def assemble(prefix, paras, order):
    """Concatenate segments in layout order; spans give each paragraph's physical [s, e)."""
    ids, spans = list(prefix), {}
    for r in order:
        s = len(ids)
        ids.extend(paras[r])
        spans[r] = (s, len(ids))
    return ids, spans


def full_text(rec, tok, order):
    """The whole prompt as one string (what assemble + suffix should decode to).
    `order` is a layout name ("aft") or a list of roles."""
    if isinstance(order, str):
        order = rec["layouts"][order]
    msgs = [{"role": "user",
             "content": INSTRUCTION + "\n\n"
             + "".join(para_text(rec["paragraphs"][r]) for r in order)
             + question_text(rec["question"])}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def closed_book_ids(tok, question):
    msgs = [{"role": "user", "content": CLOSED_BOOK_FMT.format(question=question)}]
    out = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    if hasattr(out, "input_ids"):          # newer transformers return a BatchEncoding
        out = out["input_ids"]
    return list(out)
