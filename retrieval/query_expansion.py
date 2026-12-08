"""Deterministic clinical Perfusion Technology query expansion for varied user phrasings."""

import re
from typing import Dict, List, Tuple

# Ordered clinical abbreviation / synonym mappings (word-boundary matched, case-insensitive).
# Each entry maps a pattern -> extra canonical terms to append when not already present.
_PERFUSION_EXPANSIONS: List[Tuple[str, str]] = [
    (r"\bcpb\b", "cardiopulmonary bypass"),
    (r"\bcardiopulmonary\s+bypass\b", "CPB extracorporeal circulation"),
    (r"\becc\b", "extracorporeal circulation cardiopulmonary bypass"),
    (r"\bhlm\b", "heart-lung machine cardiopulmonary bypass"),
    (r"\bheart[\s-]+lung\s+machine\b", "HLM cardiopulmonary bypass"),
    (r"\becmo\b", "extracorporeal membrane oxygenation"),
    (r"\bextracorporeal\s+membrane\s+oxygenation\b", "ECMO"),
    (r"\bva[\s-]*ecmo\b", "venoarterial extracorporeal membrane oxygenation"),
    (r"\bvv[\s-]*ecmo\b", "venovenous extracorporeal membrane oxygenation"),
    (r"\bact\b", "activated clotting time heparin"),
    (r"\bactivated\s+clotting\s+time\b", "ACT heparin anticoagulation"),
    (r"\bufh\b", "unfractionated heparin"),
    (r"\bblood\s+thinner(?:s)?\b", "heparin anticoagulation ACT"),
    (r"\bheparin\s+reversal\b", "protamine neutralization"),
    (r"\bprotamine\b", "heparin neutralization reversal"),
    (r"\bat[\s-]*iii\b|\bantithrombin\b", "antithrombin III heparin resistance"),
    (r"\bhit\b", "heparin induced thrombocytopenia"),
    (r"\bdhca\b", "deep hypothermic circulatory arrest"),
    (r"\bdeep\s+hypothermic\s+circulatory\s+arrest\b", "DHCA hypothermia"),
    (r"\bmuf\b", "modified ultrafiltration hemofiltration"),
    (r"\bcuf\b", "conventional ultrafiltration hemofiltration"),
    (r"\bzbuf\b", "zero balance ultrafiltration"),
    (r"\bultrafiltration\b|\bhemofiltration\b", "MUF CUF ultrafiltration"),
    (r"\bvavd\b", "vacuum assisted venous drainage"),
    (r"\bkavd\b", "kinetic assisted venous drainage"),
    (r"\balf\b", "arterial line filter microemboli"),
    (r"\bdo2\b", "oxygen delivery"),
    (r"\bvo2\b", "oxygen consumption"),
    (r"\bsvo2\b", "mixed venous oxygen saturation"),
    (r"\bbsa\b", "body surface area"),
    (r"\bsvr\b", "systemic vascular resistance"),
    (r"\bmap\b", "mean arterial pressure"),
    (r"\bcvp\b", "central venous pressure"),
    (r"\bpcwp\b", "pulmonary capillary wedge pressure"),
    (r"\biabp\b", "intra-aortic balloon pump counterpulsation"),
    (r"\bvad\b|\blvad\b|\brvad\b", "ventricular assist device"),
    (r"\bhct\b", "hematocrit hemodilution"),
    (r"\babg\b", "arterial blood gas PaO2 PaCO2 pH"),
    (r"\bnirs\b", "near infrared spectroscopy cerebral oximetry"),
    (r"\bsirs\b", "systemic inflammatory response syndrome"),
    (r"\bcp\b", "cardioplegia myocardial protection"),
    (r"\bcardioplegia\b", "myocardial protection arrest"),
    (r"\bsweep\s+gas\b", "PaCO2 carbon dioxide clearance oxygenator"),
    (r"\bfio2\b", "oxygenator PaO2 fraction inspired oxygen"),
    (r"\balpha[\s-]*stat\b", "pH-stat hypothermia blood gas management"),
    (r"\bph[\s-]*stat\b", "alpha-stat hypothermia blood gas management"),
    (r"\broller\s+pump\b", "occlusion non-pulsatile positive displacement pump"),
    (r"\bcentrifugal\s+pump\b", "afterload dependent kinetic non-occlusive pump"),
    (r"\bair\s+embolism\b|\bair\s+in\s+(?:the\s+)?(?:line|tubing|circuit)\b", "massive air embolism de-airing retrograde cerebral perfusion"),
    (r"\bwean(?:ing)?\b", "termination separation from cardiopulmonary bypass"),
    (r"\bprim(?:e|ing)\b", "priming volume crystalloid hemodilution circuit"),
]

_CONVERSATIONAL_WRAPPERS = (
    r"^\s*(?:can you|could you|please|kindly|tell me|explain|describe|discuss|summarize|give me|create|generate|write|list|what is|what are|how does|how do|why does|why do|define)\s+",
    r"\b(?:in simple words|in simple terms|like i'?m a beginner|like a student|easily|briefly|in short|in one line|short answer|step by step|as bullet points|as a table|with examples?|for viva|viva questions?(?: and answers?)?|flashcards?|mnemonics?|quiz me on|from the (?:given )?(?:documents?|textbook|notes|pdfs?))\b",
)


def expand_perfusion_query(query: str) -> str:
    """
    Append canonical Perfusion Technology equivalents for abbreviations/colloquial phrases
    so BM25 and dense search match regardless of how the user phrases a clinical question.
    """
    if not query or not query.strip():
        return query

    extra_tokens: List[str] = []
    seen = set(re.findall(r"[a-z0-9]+", query.lower()))

    for pattern, expansion in _PERFUSION_EXPANSIONS:
        if re.search(pattern, query, re.IGNORECASE):
            for word in expansion.split():
                norm = word.lower().strip("-.,")
                if norm and norm not in seen:
                    seen.add(norm)
                    extra_tokens.append(word)

    if not extra_tokens:
        return query
    return f"{query.strip()} {' '.join(extra_tokens)}"


def focus_search_query(query: str) -> str:
    """
    Strip conversational/formatting wrapper phrases and apply clinical expansion
    to produce a focused search query when users ask in varied styles.
    """
    if not query or not query.strip():
        return query

    focused = query.strip()
    for pat in _CONVERSATIONAL_WRAPPERS:
        focused = re.sub(pat, " ", focused, flags=re.IGNORECASE)
    focused = re.sub(r"\s+", " ", focused).strip(" ?.,!:")

    if len(focused) < 3:
        focused = query.strip()

    return expand_perfusion_query(focused)
