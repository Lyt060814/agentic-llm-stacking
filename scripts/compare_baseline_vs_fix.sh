#!/bin/bash

# ============================================================================
# Compare Baseline (main) vs Fixed (fix-degradation-quick-fix) Branch
# ============================================================================
# This script runs the complete Molecule_captioning experiment on both
# branches and saves results for comparison.
#
# Usage: bash scripts/compare_baseline_vs_fix.sh
# ============================================================================

set -e  # Exit on error

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
TASK="Molecule_captioning"
TOOLS="['SMILES2Description','TextChemT5']"
TOP_N=5
TOOL_NUMBER=2
TRAIN_DATA_NUMBER=100

RESULT_DIR="Result/Stacking/${TASK}"
LOG_DIR="log"
BACKUP_BASE="backups/comparison_$(date +%Y%m%d_%H%M%S)"
BACKUP_MAIN="${BACKUP_BASE}/main_baseline"
BACKUP_FIX="${BACKUP_BASE}/fix_degradation"

# ============================================================================
# Helper Functions
# ============================================================================

print_header() {
    echo ""
    echo -e "${BLUE}============================================================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}============================================================================${NC}"
    echo ""
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_info() {
    echo -e "${YELLOW}→ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

check_directory() {
    if [ ! -d "$1" ]; then
        print_error "Directory not found: $1"
        exit 1
    fi
}

backup_results() {
    local backup_dir=$1
    local branch_name=$2

    print_info "Backing up results to: ${backup_dir}"

    # Create backup directory
    mkdir -p "${backup_dir}"

    # Backup Result directory
    if [ -d "${RESULT_DIR}" ]; then
        cp -r "${RESULT_DIR}"/* "${backup_dir}/" 2>/dev/null || true
        print_success "Backed up ${RESULT_DIR}"
    fi

    # Backup log files (find latest log files created in last hour)
    if [ -d "${LOG_DIR}" ]; then
        find "${LOG_DIR}" -name "*${TASK}*" -mmin -120 -type f -exec cp {} "${backup_dir}/" \; 2>/dev/null || true
        print_success "Backed up log files"
    fi

    # Save branch info
    echo "Branch: ${branch_name}" > "${backup_dir}/branch_info.txt"
    echo "Commit: $(git rev-parse HEAD)" >> "${backup_dir}/branch_info.txt"
    echo "Date: $(date)" >> "${backup_dir}/branch_info.txt"
    echo "Command: python main.py --Task ${TASK} --tools \"${TOOLS}\" --topN ${TOP_N} --tool_number ${TOOL_NUMBER} --train_data_number ${TRAIN_DATA_NUMBER}" >> "${backup_dir}/branch_info.txt"

    print_success "Saved branch metadata"
}

cleanup_results() {
    print_info "Cleaning up result directory..."

    if [ -d "${RESULT_DIR}" ]; then
        rm -rf "${RESULT_DIR}"/*
        mkdir -p "${RESULT_DIR}"
        print_success "Cleaned ${RESULT_DIR}"
    fi
}

run_experiment() {
    local branch_name=$1

    print_header "Running Experiment on ${branch_name} Branch"

    print_info "Command: python main.py --Task ${TASK} --tools \"${TOOLS}\" --topN ${TOP_N} --tool_number ${TOOL_NUMBER} --train_data_number ${TRAIN_DATA_NUMBER}"
    echo ""

    # Run the experiment
    conda run -n ChemAmp python main.py \
        --Task "${TASK}" \
        --tools "${TOOLS}" \
        --topN ${TOP_N} \
        --tool_number ${TOOL_NUMBER} \
        --train_data_number ${TRAIN_DATA_NUMBER}

    local exit_code=$?

    if [ $exit_code -eq 0 ]; then
        print_success "Experiment completed successfully"
    else
        print_error "Experiment failed with exit code ${exit_code}"
        exit $exit_code
    fi
}

# ============================================================================
# Main Script
# ============================================================================

print_header "Baseline vs Fix Comparison Experiment"

echo "Configuration:"
echo "  Task: ${TASK}"
echo "  Tools: ${TOOLS}"
echo "  Top N: ${TOP_N}"
echo "  Tool Number: ${TOOL_NUMBER}"
echo "  Training Samples: ${TRAIN_DATA_NUMBER}"
echo "  Backup Location: ${BACKUP_BASE}"
echo ""

# Check if we're in the right directory
if [ ! -f "main.py" ]; then
    print_error "main.py not found. Please run this script from the ChemHAS root directory."
    exit 1
fi

# Save current branch
ORIGINAL_BRANCH=$(git branch --show-current)
print_info "Current branch: ${ORIGINAL_BRANCH}"

# Check for uncommitted changes
if ! git diff-index --quiet HEAD --; then
    print_error "You have uncommitted changes. Please commit or stash them first."
    git status --short
    exit 1
fi

print_success "Git status clean"
echo ""

# ============================================================================
# Part 1: Run on Main Branch
# ============================================================================

print_header "Part 1/2: Testing Main Branch (Baseline)"

print_info "Checking out main branch..."
git checkout main
print_success "Switched to main branch"

# Run experiment
run_experiment "main"

# Backup results
backup_results "${BACKUP_MAIN}" "main"

# Cleanup
cleanup_results

print_success "Main branch testing complete"

# ============================================================================
# Part 2: Run on Fix Branch
# ============================================================================

print_header "Part 2/2: Testing Fix Branch (fix-degradation-quick-fix)"

print_info "Checking out fix-degradation-quick-fix branch..."
git checkout fix-degradation-quick-fix
print_success "Switched to fix-degradation-quick-fix branch"

# Run experiment
run_experiment "fix-degradation-quick-fix"

# Backup results
backup_results "${BACKUP_FIX}" "fix-degradation-quick-fix"

# Cleanup (optional for fix branch)
cleanup_results

print_success "Fix branch testing complete"

# ============================================================================
# Return to Original Branch
# ============================================================================

print_info "Returning to original branch: ${ORIGINAL_BRANCH}"
git checkout "${ORIGINAL_BRANCH}"
print_success "Returned to ${ORIGINAL_BRANCH}"

# ============================================================================
# Generate Summary
# ============================================================================

print_header "Experiment Complete - Generating Summary"

SUMMARY_FILE="${BACKUP_BASE}/comparison_summary.txt"

cat > "${SUMMARY_FILE}" << EOF
============================================================================
Baseline vs Fix Comparison Summary
============================================================================

Experiment Date: $(date)
Task: ${TASK}
Training Samples: ${TRAIN_DATA_NUMBER}

Configuration:
  Tools: ${TOOLS}
  Top N: ${TOP_N}
  Tool Number: ${TOOL_NUMBER}

Results Location:
  Baseline (main):       ${BACKUP_MAIN}
  Fix (quick-fix):       ${BACKUP_FIX}

Branches Tested:
  1. main (baseline)
     Commit: $(cd "${BACKUP_MAIN}" && cat branch_info.txt | grep "Commit:")

  2. fix-degradation-quick-fix
     Commit: $(cd "${BACKUP_FIX}" && cat branch_info.txt | grep "Commit:")

============================================================================
Next Steps:
============================================================================

1. Analyze results:
   - Compare BLEU-2 scores across all stacking structures
   - Identify which structures benefited most from the fix
   - Check for any regressions

2. Generate comparison report:
   python scripts/analyze_comparison.py ${BACKUP_BASE}

3. Review detailed results:
   - Baseline: ls ${BACKUP_MAIN}/*.json
   - Fixed:    ls ${BACKUP_FIX}/*.json

============================================================================
EOF

cat "${SUMMARY_FILE}"

print_success "Summary saved to: ${SUMMARY_FILE}"

# List result files
echo ""
print_info "Baseline results:"
ls -1 "${BACKUP_MAIN}"/*.json 2>/dev/null | head -5 || echo "  (No JSON files found)"
echo "  ... (use 'ls ${BACKUP_MAIN}' to see all)"

echo ""
print_info "Fix results:"
ls -1 "${BACKUP_FIX}"/*.json 2>/dev/null | head -5 || echo "  (No JSON files found)"
echo "  ... (use 'ls ${BACKUP_FIX}' to see all)"

echo ""
print_header "All Done!"
echo -e "${GREEN}Results are ready for analysis in:${NC}"
echo -e "${YELLOW}${BACKUP_BASE}${NC}"
echo ""
