# The paper's results, step by step. `make help` lists the steps in order, and each one needs the steps before it.
PY ?= python
DATA ?= data
RUNS ?= runs
JOBS ?= 8
CLI = $(PY) src/main.py
ROT = $(RUNS)/mmfit/rot

# Every evaluation runs on one thread, as the published numbers did, and JOBS of them run at once.
export MMFIT_NPZ ?= $(DATA)/mmfit/mmfit_w100_h20.npz
export NTHREADS = 1
export OMP_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1

help:  ## list the steps
	@grep -E '^[a-z-]+:.*## ' Makefile | sed 's/:.*## /: /'

install:  ## install the dependencies and the test tools
	$(PY) -m pip install -r requirements.txt

test:  ## unit tests on made-up data (CPU, seconds)
	$(PY) -m pytest -q

lint:  ## style and error checks
	$(PY) -m ruff check src tests

mmfit:  ## download the part of MM-Fit we use (about 700 MB) and cut it into 5 s windows
	$(CLI) fetch-mmfit $(DATA)/mmfit/raw
	$(CLI) mmfit-windows $(DATA)/mmfit/raw $(MMFIT_NPZ)

train:  ## train the watch and earbud encoders on MM-Fit (GPU, a few hours)
	$(CLI) train standard watch earbud_rot180 $(ROT)180 0,1,2
	for d in 0 10 20 45 90; do $(CLI) train standard watch earbud_rot$$d $(ROT)$$d 0,1,2 --wrist-from $(ROT)180 || exit 1; done
	$(CLI) train xsession watch earbud_rot180 $(RUNS)/mmfit/xsession 0,1,2

search:  ## Table 2, stages 1-3: the encoder settings, chosen on MM-Fit's validation workouts (GPU, about a day)
	for s in width=32,dil=1 width=64,dil=1 width=32,dil=3 width=64,dil=3 width=32,dil=7 width=64,dil=7; do $(CLI) search $(RUNS)/search $$s $$s || exit 1; done
	for r in 20 90; do $(CLI) search $(RUNS)/search width=32,dil=3,rot_deg=$$r width=32,dil=3 || exit 1; done
	for t in 0.15 0.3; do $(CLI) search $(RUNS)/search width=32,dil=3,rot_deg=20,tempo=$$t width=32,dil=3,tempo=$$t || exit 1; done
	$(CLI) search-report $(RUNS)/search

evaluate-mmfit:  ## MM-Fit test results and Table 2 stage 4 (CPU, about an hour)
	$(CLI) plan mmfit --runs $(RUNS) --data $(DATA) | xargs -P $(JOBS) -I{} sh -c '{}'
	mkdir -p $(RUNS)/report
	$(CLI) validate $(ROT)0 $(ROT)10 $(ROT)20 $(ROT)45 $(ROT)90 $(ROT)180 | tee $(RUNS)/report/table2_stage4.txt

windows:  ## cut our recordings into windows (needs the private recordings in data/)
	$(CLI) windows $(DATA)/marks.json $(DATA) $(RUNS)/windows
	$(CLI) windows $(DATA)/marks.json $(DATA) $(RUNS)/windows --participant E

embed:  ## pass every window through each trained encoder (minutes)
	for d in 0 10 20 45 90 180; do $(CLI) embed $(ROT)$$d $(RUNS)/windows/windows_ai.npz || exit 1; done
	for a in crop detector; do $(CLI) embed $(ROT)45 $(RUNS)/windows/windows_$$a.npz || exit 1; done

evaluate-recordings:  ## results on our recordings and the two pairs, Table 2 stage 5 (CPU, one to two hours)
	$(CLI) plan recordings --runs $(RUNS) --data $(DATA) | xargs -P $(JOBS) -I{} sh -c '{}'
	mkdir -p $(RUNS)/report
	$(CLI) validate-earbud $(RUNS)/windows/earbud_only_ai.npz $(ROT)0 $(ROT)10 $(ROT)20 $(ROT)45 $(ROT)90 $(ROT)180 | tee $(RUNS)/report/table2_stage5.txt

report:  ## every number in the paper and the error analysis, into RUNS/report
	mkdir -p $(RUNS)/report
	$(CLI) numbers --runs $(RUNS) --json $(RUNS)/report/numbers.json | tee $(RUNS)/report/numbers.txt
	$(CLI) mmfit-tables --runs $(RUNS) | tee $(RUNS)/report/mmfit_tables.txt
	$(CLI) spread --runs $(RUNS) --data $(DATA) | tee $(RUNS)/report/spread.txt
	$(CLI) error-analysis --runs $(RUNS) | tee $(RUNS)/report/error_analysis.txt

reproduce: mmfit train evaluate-mmfit windows embed evaluate-recordings report  ## everything except the search

.PHONY: help install test lint mmfit train search evaluate-mmfit windows embed evaluate-recordings report reproduce
