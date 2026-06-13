# Makefile for Neural Quantum States VMC project
# Use: make <target>

.PHONY: install test ed vmc benchmark figures heisenberg observables comparison clean all

# --- Setup ---
install:
	pip install -e .

# --- Testing ---
test:
	python -m pytest tests/ -v

# --- Exact Diagonalization ---
ed:
	python -m scripts.run_ed_sweep --sizes 4 6 8 10 12 --h-points 21

# --- Phase Transition Analysis (ED observables + figures) ---
figures-ed:
	python -m scripts.run_phase_transition_analysis --sizes 4 6 8 10 12 --h-points 21

# --- VMC single run ---
vmc:
	python -m scripts.run_vmc_tfim --N 12 --hx 1.0 --iterations 300

# --- VMC vs ED benchmark (main result) ---
benchmark:
	python -m scripts.run_vmc_benchmark --sizes 4 6 8 10 12 --iterations 300

# --- Model comparison (RBM vs MLP) ---
comparison:
	python -m scripts.run_model_comparison --sizes 8 12 --iterations 300

# --- Observable analysis (VMC vs ED magnetization + correlations) ---
observables:
	python -m scripts.run_observable_analysis --N 12 --h-points 9 --iterations 300

# --- Heisenberg extension ---
heisenberg:
	python -m scripts.run_heisenberg_benchmark --sizes 4 6 8 10 12 --iterations 400

# --- All figures ---
figures: figures-ed benchmark comparison observables

# --- Full pipeline ---
all: install test ed figures heisenberg

# --- Clean results ---
clean:
	rm -rf results/raw/*.csv results/processed/*.csv results/figures/*.png results/figures/*.pdf
