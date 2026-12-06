# Shortcuts for the commands in the README. Each target calls reproduce.sh or the CLI.
.PHONY: reproduce reproduce-gpu reproduce-fid test

reproduce:        ## verify the data, recompute every published number, draw the charts
	./reproduce.sh

reproduce-gpu:    ## also re-measure the timings on an NVIDIA GPU
	./reproduce.sh --gpu

reproduce-fid:    ## also run the matched FID-50K comparison
	./reproduce.sh --gpu --fid

test:             ## run the unit tests (CUDA tests skip without a GPU)
	python -m pytest -q
