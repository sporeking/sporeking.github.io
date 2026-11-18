SCRYER ?= scryer-prolog

.PHONY: html home-preview clean
html: output := _site
home-preview: output := .preview
html home-preview:
	@mkdir -p $(output)/publication $(output)/projects
	$(SCRYER) -f content/_prolog/site.pl -g "catch((write_site('$(output)') -> halt ; halt(1)), E, (writeq(E), nl, halt(1)))."

clean:
	$(RM) -r -- _site
