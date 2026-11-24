# Build the book with MacTeX (latexmk + XeLaTeX).
#
#   make              build build/main.pdf
#   make watch        rebuild on every save (latexmk -pvc)
#   make chapter CH=05  build only chapter 05 (fast while writing)
#   make check        check question labels and references after a full build
#   make clean        remove build/

# Use latexmk from PATH, or MacTeX's location if this shell has not picked it up yet.
LATEXMK := $(shell command -v latexmk 2>/dev/null || echo /Library/TeX/texbin/latexmk)
CHFILE = $(basename $(firstword $(wildcard chapters/$(CH)-*.tex)))

.PHONY: pdf watch chapter check clean

pdf:
	$(LATEXMK)

watch:
	$(LATEXMK) -pvc

chapter:
	@test -n "$(CH)" || { echo "usage: make chapter CH=05"; exit 1; }
	@test -n "$(CHFILE)" || { echo "no chapter matches chapters/$(CH)-*.tex"; exit 1; }
	$(LATEXMK) -jobname=chapter-$(CH) -usepretex='\includeonly{$(CHFILE)}'
	@echo "Output: build/chapter-$(CH).pdf"

check:
	sh tools/check-book.sh

clean:
	-$(LATEXMK) -C
	rm -rf build
