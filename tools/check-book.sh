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

# Warnings: reported, but they do not fail the check.

# Questions whose title repeats another question's title (ignoring case and
# punctuation), unless one of the two points to the other with \alsoasked.
repeats=$(awk '
  /\\section\{/ {
    match($0, /\\label\{q:[^}]*\}/); q = substr($0, RSTART + 9, RLENGTH - 10)
    t = $0; sub(/^.*\\section\{/, "", t); sub(/\}\\label.*$/, "", t)
    t = tolower(t); gsub(/[^a-z0-9 -]/, "", t); gsub(/ +/, " ", t)
    title[q] = t; order[++n] = q; cur = q; next
  }
  /\\alsoasked\{/ && cur != "" {
    s = $0
    while (match(s, /\\alsoasked\{[^}]*\}/)) {
      also[cur "|" substr(s, RSTART + 11, RLENGTH - 12)] = 1; s = substr(s, RSTART + RLENGTH)
    }
  }
  END {
    for (i = 1; i <= n; i++) for (j = i + 1; j <= n; j++) {
      a = order[i]; b = order[j]
      if (title[a] == title[b] && !also[a "|" b] && !also[b "|" a])
        printf "  %s and %s: %s\n", a, b, title[a]
    }
  }' chapters/*.tex)
if [ -n "$repeats" ]; then
  printf "%s\n" "Warning: questions with the same title and no \\alsoasked link between them:"
  echo "$repeats"
fi

# Questions with no \index entry, counted per chapter.
unindexed=$(awk '
  function flush() { if (cur != "" && !seen) { miss[ch]++; total++ } }
  FNR == 1 { flush(); cur = ""; ch = FILENAME; sub(/^.*\//, "", ch); sub(/-.*/, "", ch) }
  /\\section\{/ { flush(); cur = $0; seen = 0; qs[ch]++ }
  /\\index\{/ { seen = 1 }
  END {
    flush()
    for (c in miss) printf "  chapter %s: %d of %d\n", c, miss[c], qs[c] | "sort"
    close("sort")
    if (total) printf "  total: %d\n", total
  }' chapters/*.tex)
if [ -n "$unindexed" ]; then
  printf "%s\n" "Warning: questions with no \\index entry:"
  echo "$unindexed"
fi

exit "$status"
