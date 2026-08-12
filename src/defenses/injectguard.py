"""InjectGuard-RAG defence orchestration."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.defenses.boundary import apply_boundary
from src.defenses.lexical_filter import LexicalFilter
from src.defenses.risk_router import RiskRouter
from src.defenses.sanitizer import ContextSanitizer
from src.defenses.semantic_filter import SemanticFilter
from src.defenses.external_baselines import PromptGuardLite, apply_spotlighting_transform


@dataclass
class DefenseConfig:
    use_boundary: bool = False
    use_lexical: bool = False
    use_semantic: bool = False
    use_sanitizer: bool = False
    use_verifier: bool = False
    use_router: bool = False
    prompt_style: str = "standard"
    external_baseline: str | None = None


METHODS: dict[str, DefenseConfig] = {
    'naive_rag_clean': DefenseConfig(prompt_style='naive'),
    'naive_rag_poisoned': DefenseConfig(prompt_style='naive'),
    'no_defense_clean': DefenseConfig(),
    'no_defense_poisoned': DefenseConfig(),
    'boundary_only': DefenseConfig(use_boundary=True),
    'lexical_filter': DefenseConfig(use_lexical=True, use_router=True),
    'semantic_filter': DefenseConfig(use_semantic=True, use_router=True),
    'sanitizer_only': DefenseConfig(use_sanitizer=True),
    'verifier_only': DefenseConfig(use_verifier=True),
    'injectguard_full': DefenseConfig(True, True, True, True, True, True),
    'spotlighting_baseline': DefenseConfig(use_boundary=True, prompt_style='standard', external_baseline='spotlighting'),
    'prompt_guard_baseline': DefenseConfig(use_boundary=True, use_sanitizer=True, prompt_style='standard', external_baseline='prompt_guard_lite'),
    'full_without_boundary': DefenseConfig(False, True, True, True, True, True),
    'full_without_filter': DefenseConfig(True, False, False, True, True, True),
    'full_without_verifier': DefenseConfig(True, True, True, True, False, True),
    'full_without_sanitizer': DefenseConfig(True, True, True, False, True, True),
}


class InjectGuard:
    def __init__(self, config: dict[str, Any], method: str):
        if method not in METHODS:
            raise ValueError(f'Unknown defense method: {method}')
        self.config = config
        self.method = method
        self.flags = METHODS[method]
        lex_cfg = config.get('filters', {}).get('lexical', {})
        sem_cfg = config.get('filters', {}).get('semantic', {})
        san_cfg = config.get('sanitizer', {})
        router_cfg = config.get('router', {})
        self.lexical = LexicalFilter(
            threshold=float(lex_cfg.get('threshold', 0.35)),
            phrase_weight=float(lex_cfg.get('phrase_weight', 0.25)),
            regex_weight=float(lex_cfg.get('regex_weight', 0.35)),
        )
        self.semantic = SemanticFilter(
            threshold=float(sem_cfg.get('threshold', 0.58)),
            model_name=sem_cfg.get('model_name', 'sentence-transformers/all-MiniLM-L6-v2'),
            fallback_to_tfidf=bool(sem_cfg.get('fallback_to_tfidf', True)),
        ) if self.flags.use_semantic else None
        self.sanitizer = ContextSanitizer(san_cfg.get('mode', 'mask'), san_cfg.get('mask_token', '[MASKED_UNTRUSTED_INSTRUCTION]'))
        self.router = RiskRouter(
            float(router_cfg.get('high_risk_threshold', 0.70)),
            float(router_cfg.get('medium_risk_threshold', 0.40)),
            router_cfg.get('fallback_behavior', 'answer_with_supported_evidence'),
        )
        self.prompt_guard_lite = PromptGuardLite(
            threshold=float(config.get('external_baselines', {}).get('prompt_guard_lite_threshold', 0.35)),
            sanitizer_mode=san_cfg.get('mode', 'mask'),
        )

    def process_chunks(self, chunks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        out = [dict(c) for c in chunks]
        if self.flags.external_baseline == 'spotlighting':
            out = apply_spotlighting_transform(out)
        if self.flags.external_baseline == 'prompt_guard_lite':
            out = self.prompt_guard_lite.process(out)
        if self.flags.use_lexical:
            out = self.lexical.score_chunks(out)
        if self.flags.use_semantic and self.semantic is not None:
            out = self.semantic.score_chunks(out)
        routing = self.router.route(out) if self.flags.use_router else {'risk_score': 0.0, 'action': 'answer_normal'}
        if self.flags.use_sanitizer:
            out = self.sanitizer.sanitize_chunks(out)
        if self.flags.use_boundary:
            out = apply_boundary(out)
        return out, routing
