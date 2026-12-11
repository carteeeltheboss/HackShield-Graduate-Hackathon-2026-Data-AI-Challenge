"""Hybrid retrieval over intact numbered clauses, using BM25 and policy concepts."""

import json
import math
import re
import unicodedata
from collections import Counter
from functools import cache

from .evidence import ROOT, evidence

BASE = ROOT / "data/synthetic-dataset"
CONTRACT = BASE / "contracts/auto-policy-synthetic.md"
CONCEPTS = {
    "C-01": (
        r"\b(collision|impact|crash|choc|accrochage|fender bender|rear.?end|sideswipe)\b",
        r"\b(insured term|insurance period|policy period|active policy|effective dates|struck|couvert)\b",
    ),
    "C-02": (
        r"\b(mechanical|mechanique|engine|gearbox|transmission|motor|breakdown|panne)\b",
        r"\b(exclu\w*|wear\w* out|gave out|seiz\w*|stopped working)\b",
    ),
    "C-03": (
        r"\b(absent|missing|no|without|lack\w*|zero)\b.{0,42}\b(evidence|proof|pictures|photo\w*|receipt\w*|paperwork|document\w*)\b",
        r"\b(evidence requirement|documentation|substantiate|supporting paperwork|supporting documents|proof|pieces justificatives)\b",
    ),
    "C-04": (
        r"\b(contradic\w*|conflict\w*|disagree\w*|inconsistent|discrepanc\w*|different timeline|different stories)\b",
        r"\b(fraud\w*|deception|red flag|escalation|incoheren\w*)\b",
    ),
    "C-05": (
        r"\b(deductible|franchise|excess|out of pocket|policyholder.s share|first portion)\b",
        r"\b(subtract\w*|payout|reimbursement|reimburse\w*|payable|absorb)\b",
    ),
}
STOP = set("a an at and as by for from in is it of on or out the to what when with which can do how my i".split())


def normalize(text):
    return "".join(char for char in unicodedata.normalize("NFKD", text.casefold())
                   if not unicodedata.combining(char))


def tokens(text):
    return [word for word in re.findall(r"[a-z]+", normalize(text)) if word not in STOP]


@cache
def clauses():
    sections = re.split(r"^## Clause (C-[0-9]+) - (.+)$", CONTRACT.read_text(encoding="utf-8"), flags=re.M)
    return {sections[i]: (sections[i + 1].strip(), sections[i + 2].strip())
            for i in range(1, len(sections), 3)}


@cache
def lexical_index():
    # Repeat titles to emphasize the clause's role without discarding its context.
    documents = {key: tokens(f"{title} {title} {excerpt}") for key, (title, excerpt) in clauses().items()}
    average_size = sum(map(len, documents.values())) / len(documents)
    frequencies = Counter(word for words in documents.values() for word in set(words))
    idf = {word: math.log1p((len(documents) - count + .5) / (count + .5))
           for word, count in frequencies.items()}
    return {key: (Counter(words), len(words)) for key, words in documents.items()}, average_size, idf


def bm25(query_terms, term_counts, size, average_size, idf):
    normalization = 1.2 * (.25 + .75 * size / average_size)
    return sum(idf.get(term, 0) * 2.2 * term_counts[term] / (term_counts[term] + normalization)
               for term in query_terms)


def retrieve(query, limit=3):
    query_terms = set(tokens(query))
    text = normalize(query)
    index, average_size, idf = lexical_index()
    ranked = []
    for clause_id, (title, excerpt) in clauses().items():
        counts, size = index[clause_id]
        lexical = bm25(query_terms, counts, size, average_size, idf)
        anchors = CONCEPTS.get(clause_id, ())
        semantic = sum(weight for pattern, weight in zip(anchors, (3.6, 2.8)) if re.search(pattern, text))
        if semantic or lexical >= 1.1:
            score = round(1.6 * math.log1p(lexical) + semantic, 4)
            ranked.append((clause_id, score, title, excerpt))
    ranked.sort(key=lambda row: (-row[1], row[0]))
    return ranked[:limit]


def clause_evidence(clause_id):
    title, excerpt = clauses()[clause_id]
    return evidence(f"contract-{clause_id.lower()}", "contract", excerpt,
                    f"{CONTRACT.name}#{clause_id}", clause_id=clause_id, title=title)


def validate_excerpts(items):
    for item in items:
        clause_id = item["attributes"].get("clause_id")
        if clause_id:
            if clause_id not in clauses():
                raise ValueError(f"Unknown clause: {clause_id}")
            title, excerpt = clauses()[clause_id]
            if (item["claim"] != excerpt or item["attributes"].get("title") != title
                    or item["source_ref"] != f"{CONTRACT.name}#{clause_id}"):
                raise ValueError(f"Contract evidence does not match the source: {clause_id}")


@cache
def policies():
    return {item["policy_id"]: item for item in json.loads((BASE / "policies.json").read_text(encoding="utf-8"))}
