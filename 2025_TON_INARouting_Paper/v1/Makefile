
target = main
TEX = pdflatex
BIB = bibtex

# TEX = xelatex
# BIB = biber

# DOCS = VIM linux_tools shell text_processing

files = $(wildcard *.tex) $(wildcard */*.tex) $(wildcard */*.pdf) Makefile
src = $(filter-out main.pdf, $(files))

.PHONY : all compile config pull push show clean send
all: $(target).pdf

config:
	git config credential.helper store
	# git config credential.helper cache
	# git config credential.helper 'cache --timeout=32000000'

pull:
	git pull

push:
	git commit -a -m "update" || true
	git push  || true

$(target).pdf: $(src)
	$(TEX) $(target).tex
	$(BIB) $(target)
	$(TEX) $(target).tex
	$(TEX) $(target).tex

display: 
	evince $(target).pdf 1>/dev/null 2>/dev/null &


clean:
	rm -f *.aux *.bbl *.blg *.out *.log $(target).pdf 


