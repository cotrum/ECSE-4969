# ECSE-4969 Quantum Information Processing Project Repository
Mary Cotrupi, Leila Emil Mamedova, Demetri Sotirelis  

In this project, we explore quantum advantage in machine learning. Specifically, we reproduce results obtained in a 2021 paper (Huang et al. - Power of data in quantum machine learning) that show quantum advantage in machine learning applications under certain conditions.

The live LaTeX report document is up on [Overleaf](https://www.overleaf.com/project/6ae229402942d430ac48c84f)
The LaTeX Report Source is also on overleaf [here](https://www.overleaf.com/project/6b1332396791b95181247668/share#d42e99f6efe7ce5c37fd04c0d776e84d529ebb2020c4596b)
The slides are also on Overleaf, [here](https://www.overleaf.com/project/6b133291b0e7561057541c64/share#cf099fbcb2ed5842a19cae2a15ba16e7df7b8f65b2416198)

## Repository Structure

| Directory | Purpose |
| --------- | ------- | 
|`./Reference Papers` | This directory contains scientific papers to be referenced in our final report. |
| `./Code` | This directory contains any code we wrote over the course of this project. |
| `./Notes` | This directory contains helpful insight on different topics we came accross, that are not part of the report or from scientific papers.|
| `./Report Source` | This folder contains the LaTeX source code for our final report and any other deliverables we produce along the way. |
| `./Data`	| This directory owns data generated or used to train our SVMs.	|

## Code

`Project.ipynb` contains the separation-gap experiment. Run its setup cells, restart
the kernel if packages were installed, then run the notebook from top to bottom.
The IBM cells use a locally saved `QiskitRuntimeService` account with access to
`ibm_rensselaer`; credentials are not embedded in the notebook.

The main sweep uses 40 balanced training points, 40 fixed validation points, and
100 fixed test points, across five gaps and three seeds. It compares exact,
finite-shot, and noisy quantum kernels. The assumed noise strengths are 0.2%
single-qubit depolarization, 2% CX depolarization, and 2% readout flips.
The separate hardware pilot uses 8 training, 8 validation, and 16 test points,
three gaps, three seeds, and 512 shots, with matched simulation controls.
The classical benchmark is left for Leila.

Datasets, raw kernels, result tables, plots, and IBM job IDs are saved under
`Data/gap_experiment/`. Reruns reuse cached kernels and hardware job IDs.
The hardware cells first submit a service-side dry run, then submit a real QPU
job if no saved job ID exists. Keep `hardware_jobs.json` to retrieve the existing
job rather than submit another. Accuracy error bars show standard deviations
across training seeds on a shared held-out test set.
Use a new `RESULTS_DIR` when changing experiment settings so cached results
continue to describe the configuration that produced them.

Right now, the `./Code` directory contains the files to reproduce the results of the first paper. To do so, simply run the python files with no arguments in the following order:
 - `generate_dataset.py` which puts a random dataset in `./Data`
 - `table.py` which simulates the similarity table method.
 - `voting.py` which simulates the many shot voting method.
 - `chart.py` charts data as described throughout Havlicek's paper.
 
 Later, this will be rearranged and possibly all of these source files will be stored under a "Havlicek" directory, or tagged with [Havlicek] in their file names as we dive into Huang's paper.
