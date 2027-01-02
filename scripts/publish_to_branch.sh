#!/usr/bin/env bash
# Copy a file or directory to a path of another branch of this repository and push it,
# creating the branch (orphan) if needed and retrying if a concurrent job pushed first.
# Used by the workflows to keep data, models and reports out of the main branch.
#     scripts/publish_to_branch.sh <branch> <source> <destination in branch> <message>
set -euo pipefail
BRANCH="$1" SOURCE="$2" DEST="$3" MESSAGE="$4"
WORK="$(mktemp -d)"
STAGE="$(mktemp -d)"
cp -r "$SOURCE" "$STAGE/item"

for attempt in 1 2 3 4 5; do
  rm -rf "$WORK" && mkdir -p "$WORK"
  if git fetch --depth 1 origin "$BRANCH" 2>/dev/null; then
    git worktree add --force --detach "$WORK" "origin/$BRANCH"
  else
    git worktree add --force --detach "$WORK"
    git -C "$WORK" checkout --orphan "$BRANCH"
    git -C "$WORK" rm -rq --cached . && git -C "$WORK" clean -fdqx
  fi
  rm -rf "${WORK:?}/$DEST"
  mkdir -p "$(dirname "$WORK/$DEST")"
  cp -r "$STAGE/item" "$WORK/$DEST"
  git -C "$WORK" add -A
  if git -C "$WORK" diff --cached --quiet; then
    echo "Nothing to publish to $BRANCH:$DEST"
    git worktree remove --force "$WORK"
    exit 0
  fi
  git -C "$WORK" commit -qm "$MESSAGE"
  if git -C "$WORK" push origin "HEAD:$BRANCH"; then
    git worktree remove --force "$WORK"
    exit 0
  fi
  git worktree remove --force "$WORK"
  sleep $((attempt * 10))
done
echo "Could not push to $BRANCH" >&2
exit 1
