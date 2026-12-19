import math
import re
from dataclasses import dataclass
from typing import Dict, Optional, Sequence
from backend.app.utils.helpers import tokenize_simple
from backend.app.utils.logging import get_logger

logger = get_logger(__name__)

ANTONYM_PAIRS = [
    ("preserve", "delete"),
    ("preserves", "deleting"),
    ("cpu", "gpu"),
    ("enable", "disable"),
    ("increase", "decrease"),
    ("reduce", "increase"),
    ("supported", "unsupported"),
    ("abstain", "fabricate"),
    ("true", "false"),
    ("always", "never"),
]


@dataclass
class NLIScores:
    entailment: float
    contradiction: float
    neutral: float


def map_nli_logits(logits: Sequence[float], id2label: Optional[Dict] = None) -> NLIScores:
    """Convert raw CrossEncoder logits to probabilities using model config id2label mapping."""
    vals = [float(x) for x in logits]
    if not vals:
        return NLIScores(entailment=0.0, contradiction=0.0, neutral=1.0)
    max_v = max(vals)
    exps = [math.exp(v - max_v) for v in vals]
    total = sum(exps) or 1.0
    probs = [e / total for e in exps]

    # Normalize id2label keys to ints if provided as strings ("0", "1", "2")
    idx_map = {"contradiction": None, "entailment": None, "neutral": None}
    if id2label:
        for raw_k, raw_v in id2label.items():
            try:
                idx = int(raw_k)
            except (TypeError, ValueError):
                continue
            name = str(raw_v).strip().lower()
            if "contradict" in name or name in ("refutes", "label_0_contradiction"):
                idx_map["contradiction"] = idx
            elif "entail" in name or name in ("supports", "label_1_entailment"):
                idx_map["entailment"] = idx
            elif "neutral" in name or "not enough" in name or name in ("label_2_neutral",):
                idx_map["neutral"] = idx

    # Default DeBERTa-v3 NLI label index convention: 0=contradiction, 1=entailment, 2=neutral
    c_idx = idx_map["contradiction"] if idx_map["contradiction"] is not None else 0
    e_idx = idx_map["entailment"] if idx_map["entailment"] is not None else 1
    n_idx = idx_map["neutral"] if idx_map["neutral"] is not None else 2

    return NLIScores(
        contradiction=probs[c_idx] if c_idx < len(probs) else 0.0,
        entailment=probs[e_idx] if e_idx < len(probs) else 0.0,
        neutral=probs[n_idx] if n_idx < len(probs) else 0.0,
    )


class BaseNLIVerifier:
    model_name: str = "base"
    last_mode: str = "MODEL"

    def score(self, premise: str, hypothesis: str) -> NLIScores:
        raise NotImplementedError


class CrossEncoderNLIVerifier(BaseNLIVerifier):
    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-small", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._model: Optional[object] = None
        self._attempted = False
        self._id2label: Optional[Dict] = None
        self.last_mode: str = "HEURISTIC_FALLBACK"
        self.last_error: Optional[str] = None

    def _lazy_load(self) -> None:
        if self._attempted:
            return
        self._attempted = True
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device=self.device)
            cfg = getattr(getattr(self._model, "model", None), "config", None)
            self._id2label = getattr(cfg, "id2label", None) if cfg is not None else None
            self.last_mode = "MODEL"
            self.last_error = None
            logger.info("Loaded NLI verifier %s on %s (id2label=%s)", self.model_name, self.device, self._id2label)
        except Exception as exc:
            self.last_mode = "HEURISTIC_FALLBACK"
            self.last_error = str(exc)
            logger.warning(
                "NLI verifier '%s' unavailable (%s); using explicit HEURISTIC_FALLBACK (not neural NLI).",
                self.model_name,
                exc,
            )
            self._model = None

    def unload(self) -> None:
        self._model = None
        self._attempted = False

    def score(self, premise: str, hypothesis: str) -> NLIScores:
        self._lazy_load()
        if self._model is not None:
            logits = self._model.predict([(premise, hypothesis)])[0]
            self.last_mode = "MODEL"
            return map_nli_logits(logits, self._id2label)

        self.last_mode = "HEURISTIC_FALLBACK"
        h_tokens = set(tokenize_simple(hypothesis))
        p_tokens = set(tokenize_simple(premise))
        if not h_tokens or not p_tokens:
            return NLIScores(entailment=0.05, contradiction=0.05, neutral=0.90)

        overlap = len(h_tokens & p_tokens) / max(1, len(h_tokens))
        neg_words = {"not", "never", "no", "false", "incorrect", "cannot", "neither", "without"}
        h_neg = bool(h_tokens & neg_words)
        p_neg = bool(p_tokens & neg_words)

        antonym_conflict = any(
            (a in p_tokens and b in h_tokens) or (b in p_tokens and a in h_tokens)
            for a, b in ANTONYM_PAIRS
        )

        p_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", premise))
        h_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", hypothesis))
        number_conflict = bool(p_nums and h_nums and overlap >= 0.35 and not (h_nums <= p_nums))

        if (overlap >= 0.35 and h_neg != p_neg) or (overlap >= 0.25 and antonym_conflict) or number_conflict:
            con = min(0.92, max(0.68, overlap + 0.35))
            ent = max(0.04, (1.0 - con) * 0.4)
            return NLIScores(entailment=ent, contradiction=con, neutral=max(0.04, 1.0 - ent - con))

        ent = min(0.95, overlap * 1.15)
        con = 0.05
        neu = max(0.02, 1.0 - ent - con)
        return NLIScores(entailment=ent, contradiction=con, neutral=neu)

