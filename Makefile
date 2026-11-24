# Build the book. `make` uses latexmk (TeX Live / MacTeX); `make tectonic` needs only tectonic.
.PHONY: pdf tectonic book clean

pdf:
	latexmk

tectonic:
	mkdir -p build
	tectonic -X compile --outdir build main.tex

# Build and publish the PDF at the repository root.
book: tectonic
	cp build/main.pdf Head-of-Data-and-AI.pdf

clean:
	rm -rf build
