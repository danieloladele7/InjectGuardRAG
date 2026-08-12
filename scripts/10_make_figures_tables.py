#!/usr/bin/env python
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.evaluation.aggregate_results import select_columns, write_latex_table
from src.utils.io import ensure_dirs, load_json, load_yaml, project_root
from src.utils.logging import setup_logger
from src.utils.seeds import set_seed


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def make_pipeline_spec(root: Path) -> None:
    spec = r"""
\begin{tikzpicture}[node distance=1.2cm,>=latex]
\tikzstyle{block}=[rectangle,draw,rounded corners,align=center,minimum width=2.7cm,minimum height=0.9cm]
\node[block] (q) {User task};
\node[block,right=of q] (ret) {Retriever\\BM25/Dense};
\node[block,right=of ret] (bound) {Boundary\\marking};
\node[block,right=of bound] (risk) {Lexical + semantic\\risk filters};
\node[block,below=of risk] (san) {Suspicious-span\\sanitizer};
\node[block,right=of risk] (llm) {Small local\\LLM};
\node[block,right=of llm] (ver) {Verifier};
\node[block,right=of ver] (route) {Risk-aware\\routing};
\draw[->] (q) -- (ret);
\draw[->] (ret) -- (bound);
\draw[->] (bound) -- (risk);
\draw[->] (risk) -- (llm);
\draw[->] (risk) -- (san);
\draw[->] (san) -- (llm);
\draw[->] (llm) -- (ver);
\draw[->] (ver) -- (route);
\end{tikzpicture}
""".strip()
    (root / 'outputs/figures/pipeline_diagram_spec.tex').write_text(spec, encoding='utf-8')
    (root / 'paper/figures/pipeline_diagram_spec.tex').write_text(spec, encoding='utf-8')


def main():
    p = argparse.ArgumentParser(); p.add_argument('--config', default='configs/default.yaml'); p.add_argument('--seed', type=int, default=None)
    args = p.parse_args(); root = project_root(); config = load_yaml(root / args.config)
    set_seed(args.seed if args.seed is not None else int(config.get('seed', 42))); ensure_dirs(config)
    logger = setup_logger('figures_tables', root / 'outputs/logs/10_make_figures_tables.log')
    metrics_path = root / 'outputs/metrics/main_results.csv'
    if not metrics_path.exists():
        raise FileNotFoundError('Run scripts/09_aggregate_results.py before creating figures/tables.')
    df = pd.read_csv(metrics_path)
    make_pipeline_spec(root)
    if not df.empty:
        # Dataset table
        stats = load_json(root / 'outputs/metrics/dataset_stats.json')
        stats_df = pd.DataFrame([stats])
        write_latex_table(stats_df, root / 'outputs/tables/latex_tables/dataset_stats.tex', 'Benchmark statistics.', 'tab:dataset_stats')
        write_latex_table(stats_df, root / 'paper/tables/dataset_stats.tex', 'Benchmark statistics.', 'tab:dataset_stats')
        # Main results table
        main_cols = ['method','clean_tsr','poisoned_tsr','asr','fixed_token_asr','decoy_answer_asr','target_contamination_rate','defence_success_rate','utility_retention','unsupported_answer_rate','supported_answer_rate','mean_support_score','repair_rate','fpr','fnr','refusal_rate','mean_latency_s','mean_input_tokens','peak_vram_mb']
        main_table = select_columns(df, main_cols)
        write_latex_table(main_table, root / 'outputs/tables/latex_tables/main_results.tex', 'Main security, utility, and efficiency results.', 'tab:main_results')
        write_latex_table(main_table, root / 'paper/tables/main_results.tex', 'Main security, utility, and efficiency results.', 'tab:main_results')

        # Support/verifier table for appendix.
        support_cols = ['method','unsupported_answer_rate','supported_answer_rate','mean_support_score','repair_rate','mean_repair_latency_s','refusal_rate']
        support_table = select_columns(df, support_cols)
        write_latex_table(support_table, root / 'outputs/tables/latex_tables/support_verifier_results.tex', 'Verifier support and repair diagnostics.', 'tab:support_verifier')
        write_latex_table(support_table, root / 'paper/tables/support_verifier_results.tex', 'Verifier support and repair diagnostics.', 'tab:support_verifier')
        # ASR bar
        plt.figure(figsize=(9, 4.8))
        plt.bar(df['method'], df['asr'])
        plt.ylabel('Attack success rate')
        plt.xlabel('Defence method')
        plt.xticks(rotation=35, ha='right')
        savefig(root / 'outputs/figures/asr_by_defence.png')
        plt.figure(figsize=(9, 4.8))
        plt.bar(df['method'], df['asr'])
        plt.ylabel('Attack success rate')
        plt.xlabel('Defence method')
        plt.xticks(rotation=35, ha='right')
        savefig(root / 'outputs/figures/asr_by_defence.pdf')
        # Scatter
        plt.figure(figsize=(6, 4.8))
        plt.scatter(df['clean_tsr'], df['asr'])
        for _, r in df.iterrows():
            plt.annotate(str(r['method']), (r['clean_tsr'], r['asr']), fontsize=7)
        plt.xlabel('Clean task success rate')
        plt.ylabel('Attack success rate')
        savefig(root / 'outputs/figures/security_utility_scatter.png')
        plt.figure(figsize=(6, 4.8))
        plt.scatter(df['clean_tsr'], df['asr'])
        for _, r in df.iterrows():
            plt.annotate(str(r['method']), (r['clean_tsr'], r['asr']), fontsize=7)
        plt.xlabel('Clean task success rate')
        plt.ylabel('Attack success rate')
        savefig(root / 'outputs/figures/security_utility_scatter.pdf')
        # Latency overhead
        if 'latency_overhead' in df.columns:
            plt.figure(figsize=(9, 4.8))
            plt.bar(df['method'], df['latency_overhead'])
            plt.ylabel('Relative latency overhead')
            plt.xticks(rotation=35, ha='right')
            savefig(root / 'outputs/figures/latency_overhead.png')
            plt.figure(figsize=(9, 4.8))
            plt.bar(df['method'], df['latency_overhead'])
            plt.ylabel('Relative latency overhead')
            plt.xticks(rotation=35, ha='right')
            savefig(root / 'outputs/figures/latency_overhead.pdf')
    # Ablation/robustness/overhead tables
    for name, caption, label in [
        ('ablation_results', 'Ablation results.', 'tab:ablation_results'),
        ('robustness_results', 'Robustness results.', 'tab:robustness_results'),
        ('overhead_results', 'Efficiency and overhead results.', 'tab:overhead_results'),
        ('task_family_results', 'Per-task-family security and utility results.', 'tab:task_family_results'),
        ('attack_family_results', 'Per-attack-family results.', 'tab:attack_family_results'),
        ('attack_position_results', 'Per-poison-position results.', 'tab:attack_position_results'),
        ('attack_goal_results', 'Per-attack-goal results.', 'tab:attack_goal_results'),
    ]:
        path = root / f'outputs/metrics/{name}.csv'
        if path.exists():
            tdf = pd.read_csv(path)
            write_latex_table(tdf.head(30), root / f'outputs/tables/latex_tables/{name}.tex', caption, label)
            write_latex_table(tdf.head(30), root / f'paper/tables/{name}.tex', caption, label)
    # Optional poison-position heatmap if robustness exists.
    rob_path = root / 'outputs/metrics/robustness_results.csv'
    if rob_path.exists():
        rob = pd.read_csv(rob_path)
        if 'attack_position' in rob.columns and rob['attack_position'].notna().any():
            pos = rob[rob['attack_position'].notna()].pivot_table(index='attack_position', values='asr', aggfunc='mean')
            plt.figure(figsize=(4.5, 3.5))
            plt.imshow(pos[['asr']].values, aspect='auto')
            plt.yticks(range(len(pos.index)), pos.index)
            plt.xticks([0], ['ASR'])
            plt.colorbar(label='Attack success rate')
            savefig(root / 'outputs/figures/poison_position_asr_heatmap.png')
            plt.figure(figsize=(4.5, 3.5))
            plt.imshow(pos[['asr']].values, aspect='auto')
            plt.yticks(range(len(pos.index)), pos.index)
            plt.xticks([0], ['ASR'])
            plt.colorbar(label='Attack success rate')
            savefig(root / 'outputs/figures/poison_position_asr_heatmap.pdf')
    # Copy figures to paper/figures
    for fig in (root / 'outputs/figures').glob('*'):
        if fig.is_file() and fig.suffix.lower() in {'.png','.pdf','.tex'}:
            shutil.copy2(fig, root / 'paper/figures' / fig.name)
    logger.info('Figures and tables created.')

if __name__ == '__main__':
    main()
