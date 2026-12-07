PYTHON ?= python

.PHONY: tables figures test lint clean
tables:
	$(PYTHON) -m gete_transport tables

figures:
	$(PYTHON) -m gete_transport figures

test:
	$(PYTHON) -m pytest

lint:
	ruff check src tests
	ruff format --check src tests

clean:
	$(PYTHON) -c 'from pathlib import Path; import shutil; p = Path("outputs"); shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else None'
