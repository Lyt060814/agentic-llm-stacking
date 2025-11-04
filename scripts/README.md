# Comparison Experiment Scripts

This directory contains scripts for comparing the baseline (main branch) with the degradation fix (fix-degradation-quick-fix branch).

## 📋 Overview

The comparison experiment runs the complete Molecule_captioning task on both branches with 100 training samples, allowing for a comprehensive performance comparison.

## 🚀 Quick Start

### Prerequisites

1. **Clean working directory**: Commit or stash any changes
2. **Conda environment**: Ensure `ChemAmp` environment is set up
3. **Starting branch**: Can be on any branch (script will return you there)

### Run Complete Comparison

```bash
# Make script executable
chmod +x scripts/compare_baseline_vs_fix.sh

# Run comparison (takes ~2-3 hours)
bash scripts/compare_baseline_vs_fix.sh
```

**What the script does:**

1. ✓ Checks git status (must be clean)
2. ✓ Switches to `main` branch
3. ✓ Runs full experiment (100 training samples)
4. ✓ Backs up all results to `backups/comparison_TIMESTAMP/main_baseline/`
5. ✓ Cleans result directory
6. ✓ Switches to `fix-degradation-quick-fix` branch
7. ✓ Runs same experiment
8. ✓ Backs up results to `backups/comparison_TIMESTAMP/fix_degradation/`
9. ✓ Returns to original branch
10. ✓ Generates summary file

### Analyze Results

After the experiment completes:

```bash
# Analyze results (replace TIMESTAMP with actual value)
python scripts/analyze_comparison.py backups/comparison_YYYYMMDD_HHMMSS
```

This generates:
- Console output with detailed comparison
- `detailed_comparison_report.txt` with full analysis

## 📊 Output Structure

```
backups/comparison_YYYYMMDD_HHMMSS/
├── main_baseline/
│   ├── warmup_*.json              # Warmup phase results
│   ├── Stacking_*.json            # Stacking results
│   ├── [final_structure]_*.json  # Test set results
│   ├── Molecule_captioning_*.txt # Log file
│   └── branch_info.txt           # Branch metadata
├── fix_degradation/
│   └── (same structure as above)
├── comparison_summary.txt         # Quick summary
└── detailed_comparison_report.txt # Detailed analysis (after running analyze script)
```

## 📈 Expected Results

Based on 10-sample testing:

| Metric | Expected Improvement |
|--------|---------------------|
| Average BLEU-2 | +107% (0.357 → 0.741) |
| Success Rate | ~80% (improvements) |
| Best Case | +500% to +18000% |

## 🔧 Script Details

### `compare_baseline_vs_fix.sh`

**Configuration** (at top of script):
```bash
TASK="Molecule_captioning"
TOOLS="['SMILES2Description','TextChemT5']"
TOP_N=5
TOOL_NUMBER=2
TRAIN_DATA_NUMBER=100  # Increase for more comprehensive testing
```

**Key Features:**
- Automatic git branch management
- Clean working directory validation
- Comprehensive backup (all JSON + logs)
- Automatic cleanup between runs
- Color-coded output
- Error handling and recovery

### `analyze_comparison.py`

**Features:**
- Loads all JSON result files
- Extracts BLEU-2 scores
- Calculates improvement metrics
- Identifies best/worst changes
- Generates detailed report

**Usage:**
```bash
python scripts/analyze_comparison.py <comparison_directory>
```

## ⚠️ Important Notes

### Before Running

1. **Time Estimate**: Full experiment takes 2-3 hours
   - Warmup phase: ~30-45 min per branch
   - Stacking phase: ~45-60 min per branch
   - Test phase: ~20-30 min per branch

2. **Disk Space**: Ensure sufficient space
   - Each branch generates ~100-200 MB of results
   - Backups are permanent until manually deleted

3. **API Costs**: Using 100 training samples will incur API costs
   - Consider starting with fewer samples for testing
   - Modify `TRAIN_DATA_NUMBER` in script

### During Execution

- **Do not interrupt**: Let experiments complete
- **Monitor progress**: Check console output
- **Watch for errors**: Script will stop on errors

### Troubleshooting

**Script fails with "Experiment failed":**
- Check console output for Python errors
- Verify API keys in `.env`
- Check conda environment activation

**Git branch issues:**
- Ensure no uncommitted changes
- Verify branch names exist
- Check branch is up to date

**Missing results:**
- Check `Result/Stacking/Molecule_captioning/` exists
- Verify experiment completed (check logs)
- Look for error messages in console

## 📝 Customization

### Test with Fewer Samples

For faster testing, modify the script:

```bash
# In compare_baseline_vs_fix.sh, change:
TRAIN_DATA_NUMBER=20  # Instead of 100
```

### Different Task or Tools

```bash
# In compare_baseline_vs_fix.sh, modify:
TASK="Molecule_Design"  # or other task
TOOLS="['ChemDFM','MolXPT']"  # or other tools
```

### Custom Backup Location

```bash
# In compare_baseline_vs_fix.sh, change:
BACKUP_BASE="backups/my_custom_comparison"
```

## 📚 Related Documentation

- **Main Documentation**: `docs/degradation_fix_summary.md`
- **Branch Summary**: `docs/BRANCH_SUMMARY.md`
- **Project Overview**: `CLAUDE.md`

## 🆘 Getting Help

If you encounter issues:

1. Check script output for error messages
2. Review logs in `log/` directory
3. Verify environment setup
4. Check git status and branches
5. Review generated `comparison_summary.txt`

## 🎯 Next Steps After Comparison

1. **Analyze Results**: Run `analyze_comparison.py`
2. **Review Improvements**: Check which structures benefited most
3. **Identify Issues**: Look for any regressions
4. **Document Findings**: Update documentation with results
5. **Prepare for Merge**: If results are positive, prepare to merge fix branch

---

**Last Updated**: November 5, 2025
**Version**: 1.0
