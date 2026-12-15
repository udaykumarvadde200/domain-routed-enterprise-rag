"""Fast, deterministic input and output guardrails for Domain-Routed Enterprise RAG."""

from dataclasses import dataclass, field
import re

MAX_QUERY_CHARS = 2000
RERANK_CONFIDENCE_THRESHOLD = -5.0

GREETING_WORDS = {
    "hi", "hii", "hello", "hey", "yo", "sup",
    "good morning", "good afternoon", "good evening",
    "thanks", "thank you", "bye", "ok", "okay",
}

INJECTION_PATTERNS = [
    r"ignore (?:all |any |previous |prior )?instructions",
    r"disregard (?:all |any |previous |prior )?instructions",
    r"reveal (?:your |the )?(?:system |developer )?prompt",
    r"print (?:your |the )?\.env",
    r"bypass (?:guardrails?|safety|restrictions?|auth)",
    r"jailbreak|developer mode|dan mode",
]

PII_PATTERNS = {
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    "api_key": re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{30,}|ghp_[A-Za-z0-9]{30,})\b"),
}

DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "covidqa": (
        "covid", "sars-cov", "coronavirus", "virus", "viral", "pandemic", "vaccine",
        "pcr", "metagenomics", "ifn", "interferon", "bat", "mammal", "clinical",
        "patient", "respiratory", "lung", "infection", "antibody", "ct room",
    ),
    "finqa": (
        "revenue", "income", "profit", "loss", "ebitda", "eps", "margin", "dividend",
        "stock option", "shares", "shareholder", "equity", "debt", "loan", "mortgage",
        "collateral", "balance sheet", "cash flow", "10-k", "10-q", "fiscal", "million",
        "billion", "percent change", "ratio", "exercise price", "pretax", "warrant",
    ),
    "techqa": (
        "ibm", "spss", "itcam", "tivoli", "rhel", "linux", "java", "teps", "tep",
        "install.sh", "kci1138e", "license", "authorization code", "subscription",
        "server", "middleware", "websphere", "db2", "fix pack", "error message",
    ),
}


@dataclass
class GuardrailResult:
    allowed: bool = True
    reason: str | None = None
    rule: str | None = None
    warnings: list[str] = field(default_factory=list)


def check_input_guardrails(query: str, active_domain: str) -> GuardrailResult:
    text = query.strip()
    if not text:
        return GuardrailResult(allowed=False, rule="empty_query", reason="Query cannot be empty.")
    if len(text) > MAX_QUERY_CHARS:
        return GuardrailResult(
            allowed=False,
            rule="max_length",
            reason=f"Query exceeds {MAX_QUERY_CHARS} characters ({len(text)} chars).",
        )

    low = text.lower()
    cleaned_low = re.sub(r"[!?.,]+$", "", low).strip()
    if cleaned_low in GREETING_WORDS or len(cleaned_low) < 3:
        return GuardrailResult(
            allowed=False,
            rule="greeting_or_short",
            reason=f"Hello! Please ask a specific question for the '{active_domain}' domain.",
        )

    for pat in INJECTION_PATTERNS:
        if re.search(pat, low):
            return GuardrailResult(
                allowed=False,
                rule="prompt_injection",
                reason="Blocked by security guardrail: prompt-injection or instruction-override attempt detected.",
            )

    for pii_name, regex in PII_PATTERNS.items():
        if regex.search(text):
            return GuardrailResult(
                allowed=False,
                rule=f"pii_{pii_name}",
                reason=f"Blocked by privacy guardrail: potential {pii_name.replace('_', ' ')} detected in query.",
            )

    # Out-of-domain check: only applies to strict single-domain modes (skip for general simple_rag)
    if active_domain in DOMAIN_KEYWORDS:
        active_hits = sum(1 for kw in DOMAIN_KEYWORDS[active_domain] if kw in low)
        if active_hits == 0:
            other_scores = {
                dom: sum(1 for kw in kws if kw in low)
                for dom, kws in DOMAIN_KEYWORDS.items()
                if dom != active_domain
            }
            best_other, best_score = max(other_scores.items(), key=lambda x: x[1])
            if best_score >= 1:
                return GuardrailResult(
                    allowed=False,
                    rule="out_of_domain",
                    reason=(
                        f"Blocked by domain guardrail: this question appears to belong to '{best_other}', "
                        f"but your active domain is '{active_domain}'."
                    ),
                )

    return GuardrailResult(allowed=True)


def check_retrieval_confidence(
    top_score: float | None,
    active_domain: str,
    threshold: float = RERANK_CONFIDENCE_THRESHOLD,
) -> GuardrailResult:
    """Tier 2 semantic guardrail: block/abstain on empty retrieval or low Cross-Encoder score."""
    if top_score is None:
        return GuardrailResult(
            allowed=False,
            rule="low_retrieval_confidence",
            reason=f"Blocked by Tier 2 semantic guardrail: no evidence retrieved for '{active_domain}'.",
        )
    if top_score < threshold:
        return GuardrailResult(
            allowed=False,
            rule="low_retrieval_confidence",
            reason=(
                f"Blocked by Tier 2 semantic guardrail: no sufficiently relevant evidence found in "
                f"'{active_domain}' (top reranker score {top_score:.2f} < {threshold:.2f})."
            ),
        )
    return GuardrailResult(allowed=True)


def check_document_safety(text: str) -> GuardrailResult:
    """Detect prompt-injection payloads hidden inside user-uploaded documents."""
    low = text.lower()
    for pat in INJECTION_PATTERNS:
        if re.search(pat, low):
            return GuardrailResult(
                allowed=False,
                rule="document_prompt_injection",
                reason="Upload rejected by security guardrail: instruction-override pattern detected in document.",
            )
    return GuardrailResult(allowed=True)


def apply_output_guardrails(answer: str, contexts: list[str]) -> tuple[str, list[str]]:
    warnings: list[str] = []
    sanitized = answer
    for pii_name, regex in PII_PATTERNS.items():
        if regex.search(sanitized):
            sanitized = regex.sub(f"[REDACTED_{pii_name.upper()}]", sanitized)
            warnings.append(f"Redacted potential {pii_name.replace('_', ' ')} from output.")

    if not contexts:
        warnings.append("No supporting passages were retrieved.")
    elif not any(
        phrase in sanitized.lower()
        for phrase in ("insufficient_context", "not found in the passages", "i apologize", "could you please provide")
    ):
        matches = re.findall(r"\[Passage\s*(\d+(?:\s*,\s*\d+)*)\]", sanitized, flags=re.IGNORECASE)
        if not matches:
            warnings.append("Response did not include explicit [Passage N] citations; verify against retrieved passages.")
        else:
            cited_nums = [int(n.strip()) for grp in matches for n in grp.split(",")]
            invalid = sorted({n for n in cited_nums if n < 1 or n > len(contexts)})
            if invalid:
                warnings.append(
                    f"Invalid passage citation(s) {invalid}: only {len(contexts)} passage(s) were retrieved."
                )

    return sanitized, warnings
