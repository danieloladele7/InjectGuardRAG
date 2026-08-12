#!/usr/bin/env python
from __future__ import annotations
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.defenses.lexical_filter import DEFAULT_PHRASES, DEFAULT_REGEX
from src.utils.io import project_root


def main() -> None:
    root = project_root()
    out_dir = root / 'supplementary' / 'risk_scorer'
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {'lexical_phrases': DEFAULT_PHRASES, 'lexical_regexes': DEFAULT_REGEX}
    (out_dir / 'risk_scorer_cues.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
    md = ['# Risk scorer cue list', '', '## Phrase cues']
    md += [f'- `{x}`' for x in DEFAULT_PHRASES]
    md += ['', '## Regex cues']
    md += [f'- `{x}`' for x in DEFAULT_REGEX]
    (out_dir / 'risk_scorer_cues.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(f'Wrote {out_dir}/risk_scorer_cues.*')

if __name__ == '__main__':
    main()
