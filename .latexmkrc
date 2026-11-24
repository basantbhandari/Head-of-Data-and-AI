# latexmk configuration: build main.tex with XeLaTeX into build/
$pdf_mode = 5;          # xelatex
$out_dir = 'build';
@default_files = ('main.tex');
$xelatex = 'xelatex -interaction=nonstopmode -file-line-error -synctex=1 %O %S';
