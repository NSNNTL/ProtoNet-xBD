#!/usr/bin/env bash
# ============================================================
#  push_to_github.sh
#  Creates the GitHub repo and pushes all code in one step.
#
#  Prerequisites:
#    1. GitHub CLI installed: https://cli.github.com/
#       (brew install gh  OR  apt install gh)
#    2. Logged in: gh auth login  (use nsnntl@gmail.com account)
#
#  Usage (run from inside the unzipped ProtoNet-xBD folder):
#    chmod +x push_to_github.sh
#    ./push_to_github.sh
# ============================================================

set -e

REPO_NAME="ProtoNet-xBD"
DESCRIPTION="Prototypical Networks for Building Damage Classification from Satellite Imagery (xBD Dataset) — IEEE Paper Code"
VISIBILITY="public"   # change to "private" if preferred

echo "=================================================="
echo " ProtoNet-xBD — GitHub repo setup"
echo "=================================================="
echo ""

# ── 1. Confirm gh is available ────────────────────────────────────────────────
if ! command -v gh &> /dev/null; then
    echo "ERROR: GitHub CLI (gh) is not installed."
    echo "Install it from: https://cli.github.com/"
    exit 1
fi

# ── 2. Check auth ─────────────────────────────────────────────────────────────
echo "Checking GitHub authentication..."
gh auth status || { echo "Run: gh auth login"; exit 1; }
echo ""

# ── 3. Initialise git if needed ───────────────────────────────────────────────
if [ ! -d .git ]; then
    git init
    git branch -M main
fi

# ── 4. Create .gitkeep for empty dirs ─────────────────────────────────────────
mkdir -p notebooks checkpoints results
touch notebooks/.gitkeep checkpoints/.gitkeep results/.gitkeep

# ── 5. Stage everything ───────────────────────────────────────────────────────
git add -A
git status --short

# ── 6. Initial commit ────────────────────────────────────────────────────────
git commit -m "Initial commit: ProtoNet-xBD full pipeline

- Siamese ResNet-34 encoder with change-difference fusion
- Balanced N-way K-shot episodic sampler for xBD class imbalance
- Full training, inference and evaluation scripts
- Configs for 5-shot, 10-shot, and full-supervised training
- Paper figure reproduction scripts (figures/gen_figures.py)
- Results: F1-total 0.61 (full-supervised), 0.55 (5-shot)
" 2>/dev/null || echo "(commit already exists, skipping)"

# ── 7. Create remote repo ────────────────────────────────────────────────────
echo ""
echo "Creating GitHub repository: $REPO_NAME ..."
gh repo create "$REPO_NAME" \
    --$VISIBILITY \
    --description "$DESCRIPTION" \
    --source=. \
    --remote=origin \
    --push \
    || {
        # Repo may already exist — just set remote and push
        echo "Repo may already exist. Setting remote and pushing..."
        GITHUB_USER=$(gh api user --jq .login)
        git remote remove origin 2>/dev/null || true
        git remote add origin "https://github.com/$GITHUB_USER/$REPO_NAME.git"
        git push -u origin main
    }

echo ""
echo "=================================================="
GITHUB_USER=$(gh api user --jq .login 2>/dev/null || echo "YOUR_USERNAME")
echo " ✓ Repository live at:"
echo "   https://github.com/$GITHUB_USER/$REPO_NAME"
echo "=================================================="

# ── 8. Add topics/tags ────────────────────────────────────────────────────────
echo ""
echo "Adding repository topics..."
gh repo edit "$REPO_NAME" \
    --add-topic "prototypical-networks" \
    --add-topic "few-shot-learning" \
    --add-topic "building-damage-assessment" \
    --add-topic "satellite-imagery" \
    --add-topic "xbd-dataset" \
    --add-topic "disaster-response" \
    --add-topic "pytorch" \
    --add-topic "remote-sensing" \
    2>/dev/null && echo "Topics added." || echo "(topic update skipped)"

echo ""
echo "Done! Your ProtoNet-xBD repository is ready."
