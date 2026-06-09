# Latexmk config for zjuthesis (Ocean College undergraduate thesis)
# Engine: xelatex; bib backend: biber (biblatex)
$pdf_mode   = 5;   # 5 = xelatex
$xelatex    = 'xelatex -interaction=nonstopmode -synctex=1 -file-line-error %O %S';
$biber      = 'biber %O %B';
$bibtex_use = 2;

@default_files = ('zjuthesis.tex');
$clean_ext  = 'aux bbl bcf blg fdb_latexmk fls run.xml synctex.gz toc lof lot xdv';
