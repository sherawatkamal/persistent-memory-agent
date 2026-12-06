UV ?= uv

.PHONY: install check serve ui users evaluate

install:
	$(UV) sync --all-extras

check:
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(UV) run mypy
	$(UV) run pytest --cov --cov-fail-under=85

serve: # needs MEM_JWT_SECRET
	$(UV) run memory-agent serve

ui:
	$(UV) run streamlit run app/streamlit_app.py

users: # fictional demo learners with random passwords
	$(UV) run memory-agent seed-demo

evaluate: # rules: no model; llm: about 120 model calls with MEM_LLM_PROVIDER and MEM_LLM_MODEL
	HF_HUB_OFFLINE=1 $(UV) run python evaluation/scripts/run_eval.py rules
	HF_HUB_OFFLINE=1 $(UV) run python evaluation/scripts/run_eval.py llm
