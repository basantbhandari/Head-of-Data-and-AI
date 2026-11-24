#!/bin/sh
# Run after a full build (make). Fails if a question label no longer matches its
# printed number, or if any reference or citation is undefined.
set -eu
cd "$(dirname "$0")/.."

log=build/main.log
[ -f "$log" ] || { echo "build/main.log not found: run make first"; exit 1; }

status=0

mismatches=$(cat build/main.aux build/chapters/*.aux 2>/dev/null |
  sed -n -E 's/^\\newlabel\{q:([^}]*)\}\{\{([^}]*)\}.*/\1 \2/p' |
  awk '$1 != $2 { printf "  label q:%s is printed as question %s\n", $1, $2 }')
if [ -n "$mismatches" ]; then
  echo "Question labels that do not match their printed number:"
  echo "$mismatches"
  status=1
fi

undefined=$(grep -E "LaTeX Warning: (Reference|Citation) .* undefined" "$log" | sort -u || true)
if [ -n "$undefined" ]; then
  echo "Undefined references:"
  echo "$undefined" | sed 's/^/  /'
  status=1
fi

[ "$status" -eq 0 ] && echo "All question labels match their numbers and every reference resolves."
exit "$status"
