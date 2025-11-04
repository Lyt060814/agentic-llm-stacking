#!/usr/bin/env python3
"""
Analyze and compare results between baseline and fix branches.

Usage:
    python scripts/analyze_comparison.py backups/comparison_YYYYMMDD_HHMMSS
"""

import json
import sys
import os
from pathlib import Path
from collections import defaultdict
import statistics

def load_json_files(directory):
    """Load all JSON result files from a directory."""
    results = {}
    json_files = list(Path(directory).glob("*.json"))

    for file_path in json_files:
        filename = file_path.name
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                results[filename] = data
        except Exception as e:
            print(f"Warning: Could not load {filename}: {e}")

    return results

def extract_metrics(data):
    """Extract metrics from result data."""
    if not data or not isinstance(data, list):
        return None

    metrics = {}

    # Look for BLEU-2 scores
    bleu2_scores = []
    for item in data:
        if isinstance(item, dict):
            # Try different possible key names
            for key in ['bleu_2', 'blue2', 'bleu2', 'BLEU-2']:
                if key in item:
                    bleu2_scores.append(item[key])
                    break

    if bleu2_scores:
        metrics['bleu2_avg'] = statistics.mean(bleu2_scores)
        metrics['bleu2_median'] = statistics.median(bleu2_scores)
        metrics['bleu2_std'] = statistics.stdev(bleu2_scores) if len(bleu2_scores) > 1 else 0
        metrics['bleu2_min'] = min(bleu2_scores)
        metrics['bleu2_max'] = max(bleu2_scores)
        metrics['sample_count'] = len(bleu2_scores)

    return metrics

def compare_structures(baseline_results, fix_results):
    """Compare matching structures between baseline and fix."""
    comparisons = []

    # Find common files
    common_files = set(baseline_results.keys()) & set(fix_results.keys())

    for filename in sorted(common_files):
        baseline_metrics = extract_metrics(baseline_results[filename])
        fix_metrics = extract_metrics(fix_results[filename])

        if baseline_metrics and fix_metrics:
            improvement = fix_metrics['bleu2_avg'] - baseline_metrics['bleu2_avg']
            improvement_pct = (improvement / baseline_metrics['bleu2_avg'] * 100) if baseline_metrics['bleu2_avg'] > 0 else 0

            comparisons.append({
                'filename': filename,
                'baseline': baseline_metrics,
                'fix': fix_metrics,
                'improvement': improvement,
                'improvement_pct': improvement_pct
            })

    return comparisons

def print_comparison_report(comparisons, output_file=None):
    """Print detailed comparison report."""

    output = []

    def write(text=""):
        output.append(text)
        if output_file is None:
            print(text)

    write("=" * 80)
    write("BASELINE vs FIX - DETAILED COMPARISON REPORT")
    write("=" * 80)
    write()

    if not comparisons:
        write("No comparable results found.")
        return

    # Overall statistics
    improvements = [c['improvement'] for c in comparisons]
    improvement_pcts = [c['improvement_pct'] for c in comparisons]

    positive_improvements = [i for i in improvements if i > 0]
    negative_improvements = [i for i in improvements if i < 0]

    write("OVERALL SUMMARY")
    write("-" * 80)
    write(f"Total Structures Compared: {len(comparisons)}")
    write(f"Improved: {len(positive_improvements)} ({len(positive_improvements)/len(comparisons)*100:.1f}%)")
    write(f"Degraded: {len(negative_improvements)} ({len(negative_improvements)/len(comparisons)*100:.1f}%)")
    write(f"Unchanged: {len(comparisons) - len(positive_improvements) - len(negative_improvements)}")
    write()
    write(f"Average Improvement: {statistics.mean(improvements):+.4f} BLEU-2 ({statistics.mean(improvement_pcts):+.2f}%)")
    write(f"Median Improvement:  {statistics.median(improvements):+.4f} BLEU-2 ({statistics.median(improvement_pcts):+.2f}%)")
    write(f"Best Improvement:    {max(improvements):+.4f} BLEU-2 ({max(improvement_pcts):+.2f}%)")
    write(f"Worst Change:        {min(improvements):+.4f} BLEU-2 ({min(improvement_pcts):+.2f}%)")
    write()

    # Top improvements
    write("TOP 5 IMPROVEMENTS")
    write("-" * 80)
    top_improvements = sorted(comparisons, key=lambda x: x['improvement'], reverse=True)[:5]

    for i, comp in enumerate(top_improvements, 1):
        write(f"{i}. {comp['filename']}")
        write(f"   Baseline: {comp['baseline']['bleu2_avg']:.4f} BLEU-2")
        write(f"   Fixed:    {comp['fix']['bleu2_avg']:.4f} BLEU-2")
        write(f"   Change:   {comp['improvement']:+.4f} ({comp['improvement_pct']:+.2f}%)")
        write()

    # Worst changes (if any negative)
    if negative_improvements:
        write("TOP 5 REGRESSIONS")
        write("-" * 80)
        worst_changes = sorted(comparisons, key=lambda x: x['improvement'])[:5]

        for i, comp in enumerate(worst_changes, 1):
            write(f"{i}. {comp['filename']}")
            write(f"   Baseline: {comp['baseline']['bleu2_avg']:.4f} BLEU-2")
            write(f"   Fixed:    {comp['fix']['bleu2_avg']:.4f} BLEU-2")
            write(f"   Change:   {comp['improvement']:+.4f} ({comp['improvement_pct']:+.2f}%)")
            write()

    # Detailed table
    write("DETAILED RESULTS (ALL STRUCTURES)")
    write("-" * 80)
    write(f"{'Structure':<50} {'Baseline':>10} {'Fixed':>10} {'Change':>10} {'%':>8}")
    write("-" * 80)

    for comp in sorted(comparisons, key=lambda x: x['improvement'], reverse=True):
        filename = comp['filename']
        if len(filename) > 47:
            filename = filename[:44] + "..."

        baseline = comp['baseline']['bleu2_avg']
        fix = comp['fix']['bleu2_avg']
        change = comp['improvement']
        pct = comp['improvement_pct']

        # Add indicator
        indicator = "✓" if change > 0 else ("✗" if change < 0 else "=")

        write(f"{filename:<50} {baseline:>10.4f} {fix:>10.4f} {change:>+10.4f} {pct:>+7.1f}% {indicator}")

    write("=" * 80)

    # Save to file if specified
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(output))
        print(f"\nReport saved to: {output_file}")

    return '\n'.join(output)

def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/analyze_comparison.py <comparison_directory>")
        print("Example: python scripts/analyze_comparison.py backups/comparison_20251105_120000")
        sys.exit(1)

    comparison_dir = Path(sys.argv[1])

    if not comparison_dir.exists():
        print(f"Error: Directory not found: {comparison_dir}")
        sys.exit(1)

    baseline_dir = comparison_dir / "main_baseline"
    fix_dir = comparison_dir / "fix_degradation"

    if not baseline_dir.exists() or not fix_dir.exists():
        print(f"Error: Expected subdirectories not found:")
        print(f"  - {baseline_dir}")
        print(f"  - {fix_dir}")
        sys.exit(1)

    print(f"Loading baseline results from: {baseline_dir}")
    baseline_results = load_json_files(baseline_dir)
    print(f"  Loaded {len(baseline_results)} result files")

    print(f"Loading fix results from: {fix_dir}")
    fix_results = load_json_files(fix_dir)
    print(f"  Loaded {len(fix_results)} result files")

    print()

    # Compare results
    comparisons = compare_structures(baseline_results, fix_results)

    # Generate report
    report_file = comparison_dir / "detailed_comparison_report.txt"
    print_comparison_report(comparisons, report_file)

    print()
    print(f"Analysis complete!")
    print(f"Full report saved to: {report_file}")

if __name__ == "__main__":
    main()
