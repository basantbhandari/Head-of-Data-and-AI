# latexmk configuration for MacTeX.
#   latexmk          build build/main.pdf with XeLaTeX
#   latexmk -pvc     rebuild on every save and keep the PDF open
#   latexmk -c       remove auxiliary files (keeps the PDF)

# MacTeX installs its binaries here; GUI apps and fresh shells may not have it on PATH yet.
$ENV{'PATH'} = "/Library/TeX/texbin:$ENV{'PATH'}" if -d '/Library/TeX/texbin';

@default_files = ('main.tex');
$pdf_mode = 5;                      # XeLaTeX -> xdvipdfmx
$out_dir  = 'build';
$aux_dir  = 'build';
$xelatex  = 'xelatex -interaction=nonstopmode -halt-on-error -file-line-error -synctex=1 %O %S';
$max_repeat = 6;                    # enough runs for TOC, \chaptertoc and cross-references to settle
# makeindex runs inside build/, so give it the full path to the style (A-Z letter headings).
use Cwd qw(getcwd);
my $index_style = getcwd() . '/index.ist';
$makeindex = "makeindex -s \"$index_style\" -q %O -o %D %S";

# \include{chapters/...} writes chapters/*.aux inside the output directory, which TeX cannot create.
use File::Path qw(make_path);
make_path("$out_dir/chapters", "$out_dir/frontmatter");

# macOS viewer for latexmk -pv / -pvc.
$pdf_previewer = 'open -a Preview %S';

$clean_ext = 'synctex.gz xdv bbl run.xml';
