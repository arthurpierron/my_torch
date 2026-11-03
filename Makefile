ANALYZER	=	my_torch_analyzer
GENERATOR	=	my_torch_generator

all:	$(ANALYZER) $(GENERATOR)

$(ANALYZER):	$(ANALYZER).py
	cp $< $@
	chmod +x $@

$(GENERATOR):	$(GENERATOR).py
	cp $< $@
	chmod +x $@

clean:
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +

fclean:	clean
	rm -f $(ANALYZER) $(GENERATOR)

re:	fclean all

tests_run:
	python3 -m unittest tests/test_*.py
	bash tests/functional.sh

.PHONY:	all clean fclean re tests_run
