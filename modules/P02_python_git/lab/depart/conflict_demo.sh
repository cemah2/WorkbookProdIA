#!/usr/bin/env bash
# P02 lab, step F: create a small git repository with a merge conflict waiting to happen.
#
# Usage:  bash conflict_demo.sh [FOLDER]      (default: ~/conflit-demo)
# The folder must not exist yet. Nothing outside it is modified.
set -euo pipefail

DIR=${1:-"$HOME/conflit-demo"}
if [[ -e "$DIR" ]]; then
    echo "error: '$DIR' already exists; remove it or choose another folder" >&2
    exit 1
fi

mkdir -p "$DIR"
cd "$DIR"
git init --quiet --initial-branch=main
git config user.name "Demo"
git config user.email "demo@example.com"

cat > config.yaml <<'YAML'
model: logistic_regression
learning_rate: 0.01
batch_size: 32
YAML
git add config.yaml
git commit --quiet -m "Add the training configuration"

# A colleague, on a branch, tunes the learning rate...
git switch --quiet -c lr-tuning
sed -i 's/^learning_rate: .*/learning_rate: 0.003/' config.yaml
git commit --quiet -am "Lower the learning rate to 0.003 (best validation loss)"

# ...while main changes the same line differently, and adds a line.
git switch --quiet main
sed -i 's/^learning_rate: .*/learning_rate: 0.001/' config.yaml
echo "epochs: 20" >> config.yaml
git commit --quiet -am "Use learning rate 0.001 and train for 20 epochs"

echo "Ready: $DIR has two branches, main and lr-tuning, that both changed learning_rate."
echo "Next: cd $DIR, then follow step F of the P02 lab."
