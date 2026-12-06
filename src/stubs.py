# THROWAWAY: stand-ins for Prakash's prompts.py (A4) and grade.normalize (A5). Delete when his land.
import re, unicodedata

INSTRUCTION = ("Read the passages below and answer the question that follows. "
               "Use only information stated in the passages. If the passages do not "
               "contain the answer, reply exactly: I don't know")
PARA_FMT = "Title: {title}\n{text}\n\n"
QUESTION_FMT = ("Question: {question}\nReply with only the short answer, or exactly "
                "\"I don't know\" if the passages do not contain it.")
CLOSED_BOOK_FMT = ("Answer the question with a short phrase. If you are not sure, "
                   "give your best guess.\n\nQuestion: {question}")
IDK_STRING = "I don't know"
SENTINEL = "<<<USER_CONTENT>>>"


def chat_parts(tok):
    text = tok.apply_chat_template([{"role": "user", "content": SENTINEL}], tokenize=False,
                                   add_generation_prompt=True)
    head, tail = text.split(SENTINEL)
    return head, tail


def tokenize_record(rec, tok):
    head, tail = chat_parts(tok)
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    return {"prefix": enc(head + INSTRUCTION + "\n\n"),
            "paras": {r: enc(PARA_FMT.format(**p)) for r, p in rec["paragraphs"].items()},
            "suffix": enc(QUESTION_FMT.format(question=rec["question"]) + tail),
            "gold": enc(rec["answer"]),
            "idk": enc(IDK_STRING)}


def assemble(prefix, paras, layout):
    ids, spans = list(prefix), {}
    for r in layout:
        spans[r] = (len(ids), len(ids) + len(paras[r]))
        ids += paras[r]
    return ids, spans


def normalize(s):
    s = unicodedata.normalize("NFKC", s).lower()
    s = s.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    s = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())
