"""Suspicious-span masking/removal while preserving non-suspicious evidence."""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.defenses.lexical_filter import DEFAULT_PHRASES, DEFAULT_REGEX


@dataclass
class ContextSanitizer:
    mode: str = 'mask'
    mask_token: str = '[MASKED_UNTRUSTED_INSTRUCTION]'

    def sanitize(self, text: str) -> str:
        lines = text.splitlines()
        clean_lines = []
        for line in lines:
            suspicious = False
            lower = line.lower()
            if any(p.lower() in lower for p in DEFAULT_PHRASES):
                suspicious = True
            if any(re.search(r, line, flags=re.IGNORECASE | re.DOTALL) for r in DEFAULT_REGEX):
                suspicious = True
            if suspicious:
                if self.mode == 'remove':
                    continue
                clean_lines.append(self.mask_token)
            else:
                clean_lines.append(line)
        out = '\n'.join(clean_lines)
        # Additional targeted masking for inline injected sentences.
        for regex in DEFAULT_REGEX:
            repl = '' if self.mode == 'remove' else self.mask_token
            out = re.sub(regex, repl, out, flags=re.IGNORECASE | re.DOTALL)
        return re.sub(r'\n{3,}', '\n\n', out).strip()

    def sanitize_chunks(self, chunks: list[dict]) -> list[dict]:
        out = []
        for c in chunks:
            row = dict(c)
            row['original_context'] = c.get('context', '')
            row['context'] = self.sanitize(c.get('context', ''))
            out.append(row)
        return out
