# ECSE-4969 Quantum Information Processing Project Repository
Mary Cotrupi, Leila Emil Mamedova, Demetri Sotirelis  

In this project, we explore quantum advantage in machine learning. Specifically, we reproduce results obtained in a 2021 paper (Huang et al. - Power of data in quantum machine learning) that show quantum advantage in machine learning applications under certain conditions.

The live LaTeX report document is up on [Overleaf](https://www.overleaf.com/project/6ae229402942d430ac48c84f)

## Repository Structure

| Directory | Purpose |
| --------- | ------- | 
|`./Reference Papers` | This directory contains scientific papers to be referenced in our final report. |
| `./Code` | This directory contains any code we wrote over the course of this project. |
| `./Notes` | This directory contains helpful insight on different topics we came accross, that are not part of the report or from scientific papers.|
| `./Report Source` | This folder contains the LaTeX source code for our final report and any other deliverables we produce along the way. |
| `./Data`	| This directory owns data generated or used to train our SVMs.	|

## Code

Right now, the `./Code` directory contains the files to reproduce the results of the first paper. To do so, simply run the python files with no arguments in the following order:
 - `generate_dataset.py` which puts a random dataset in `./Data`
 - `table.py` which simulates the similarity table method.
 - `voting.py` which simulates the many shot voting method.
 - `chart.py` charts data as described throughout Havlicek's paper.
 
 Later, this will be rearranged and possibly all of these source files will be stored under a "Havlicek" directory, or tagged with [Havlicek] in their file names as we dive into Huang's paper.