# Phasonaut

LLM-agentic framework based on SciExplorer for the autonomous discovery of phase diagrams, presented in:

R. Amelung, M. Nägele, and F. Marquardt, “Fully Automated Discovery of Phase Diagrams Using Agentic Large Language Models”, arXiv:2611.26749 [cond-mat.stat-mech] (2026), https://arxiv.org/abs/2611.26749.

The framework builds on the SciExplorer framework (Phys. Rev. X 16, 031002 (2026)).

## Installation

Phasonaut requires Python 3.14 or newer.

1. Clone the repository together with the SciExplorer submodule:

   ```bash
   git clone --recurse-submodules https://github.com/R-Amelung/Phasonaut.git Phasonaut
   cd Phasonaut
   ```

   If you already cloned it without `--recurse-submodules`, run this inside the repository:

   ```bash
   git submodule update --init
   ```

2. Create and activate a new environment, for example with conda:

   ```bash
   conda create -n phasonaut python=3.14
   conda activate phasonaut
   ```

3. Install the package from the main directory (the one containing `pyproject.toml`):

   ```bash
   pip install -e .
   ```

   This installs both `phasonaut` and the `sciexplorer` version from the submodule, so SciExplorer does not need to be installed separately. Use a new environment to avoid conflicts with an existing SciExplorer installation.

4. Enter your API keys in `phasonaut/api_keys.py`, where they are empty strings by default. You only need keys for the providers you use; leave the others empty.

   `OPENAI_API_KEY_FOR_STATS` is used instead of `OPENAI_API_KEY` if `is_statistics_run = True` in the run scripts (the default), and in `LLM_critic.ipynb`. It can be the same key.

   **This file is tracked by git, so take care not to commit your keys.** To make git ignore your local changes to it, run:

   ```bash
   git update-index --skip-worktree phasonaut/api_keys.py
   ```

5. Check the installation:

   ```bash
   python -c "import sciexplorer, phasonaut.segmentation_tools, phasonaut.api_keys; print('OK')"
   ```

## Run scripts

There is one run script for each type of system:

- `Classical/statistics_single_run_ClassPhDiagDisc_script.py` for classical spin models
- `Quantum/statistics_single_run_QuantPhDiagDisc_script.py` for quantum spin models

Each execution performs one complete autonomous exploration of a single model, in which the agent runs simulated experiments, analyzes them, and submits a final phase diagram. Choose the model, the LLM and other settings in the `SET OPTIONS` block at the top of the script.

Start the run scripts from inside the `Classical/` or `Quantum/` folder, since results are saved relative to the current directory. For example:

```bash
cd Classical
python statistics_single_run_ClassPhDiagDisc_script.py
```
