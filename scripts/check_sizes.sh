#!/bin/sh
# Blocks any staged file over 10MB. Install with: ln -sf ../../scripts/check_sizes.sh .git/hooks/pre-commit
limit=10485760
fail=0
for f in $(git diff --cached --name-only --diff-filter=AM); do
  [ -f "$f" ] || continue
  size=$(wc -c < "$f")
  if [ "$size" -gt "$limit" ]; then
    echo "Blocked: $f is over 10MB ($size bytes). Add it to .gitignore."
    fail=1
  fi
done
exit $fail
