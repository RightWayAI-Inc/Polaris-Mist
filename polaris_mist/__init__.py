"""Polaris-Mist v2: Enterprise LLM Data-Loss-Prevention Gateway & Semantic Redaction SDK."""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from polaris_mist.gateway import PolarisReversibleGateway
    from polaris_mist.modeling import (
        CLAUSE_KINDS,
        ID2TAG,
        KINDS_ORDER,
        NUM_TAGS,
        TAG2ID,
        TAG_LIST,
        TASK_PREFIX,
        LinearChainCRF,
        PolarisMistModel,
        SelectiveMaskCausalWrapper,
        align_spans_to_bioes,
        apply_2d_viterbi_calibration,
        apply_selective_upper_bidirectional,
        decode_bioes_to_mentions,
        decode_bioes_to_spans,
        make_backbone_bidirectional,
        tokenize_doc_with_offsets,
    )
    from polaris_mist.pipeline import PolarisMistPipeline
    from polaris_mist.sanitizer import UTS39IntervalSanitizer

__version__ = "2.3.0"

__all__ = [
    "CLAUSE_KINDS",
    "ID2TAG",
    "KINDS_ORDER",
    "NUM_TAGS",
    "TAG2ID",
    "TAG_LIST",
    "TASK_PREFIX",
    "LinearChainCRF",
    "PolarisMistModel",
    "PolarisMistPipeline",
    "PolarisReversibleGateway",
    "SelectiveMaskCausalWrapper",
    "UTS39IntervalSanitizer",
    "align_spans_to_bioes",
    "apply_2d_viterbi_calibration",
    "apply_selective_upper_bidirectional",
    "decode_bioes_to_mentions",
    "decode_bioes_to_spans",
    "make_backbone_bidirectional",
    "tokenize_doc_with_offsets",
]

_SYMBOL_MODULES = {
    "PolarisReversibleGateway": "polaris_mist.gateway",
    "PolarisMistPipeline": "polaris_mist.pipeline",
    "UTS39IntervalSanitizer": "polaris_mist.sanitizer",
}


def __getattr__(name: str) -> Any:
    if name in __all__:
        mod_name = _SYMBOL_MODULES.get(name, "polaris_mist.modeling")
        mod = importlib.import_module(mod_name)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
