# LIGuide

Code for **Local-interaction Affinity Guidance for Target-conditioned 3D Molecular Diffusion Generation**.

LIGuide is a local-interaction affinity guidance model for target-conditioned 3D molecular generation. The code contains the diffusion backbone, the LIGuide affinity guidance network, sampling scripts, evaluation utilities, and data preprocessing scripts used for experiments on CrossDocked2020.

## Repository Structure

```text
configs/                 Training and sampling configuration files
datasets/                Protein-ligand dataset loaders
models/                  Diffusion backbone and LIGuide model modules
scripts/                 Training, sampling, evaluation, and preprocessing scripts
utils/                   Shared utilities and molecular evaluation code
```

Large files are intentionally not included in this repository. Keep datasets, checkpoints, generated molecules, logs, and evaluation outputs outside Git, or place them in ignored directories such as `data/`, `pretrained_models/`, `logs/`, and `outputs/`.

## Environment

The code was developed with Python 3.8 and PyTorch/PyTorch Geometric. A typical environment can be created as follows:

```bash
conda create -n liguide python=3.8.17
conda activate liguide

conda install pytorch=1.13.1 pytorch-cuda=11.6 -c pytorch -c nvidia
conda install pyg=2.2.0 -c pyg
conda install rdkit=2022.03.2 openbabel=3.1.1 tensorboard=2.13.0 pyyaml=6.0 easydict=1.9 python-lmdb=1.4.1 -c conda-forge

pip install meeko==0.1.dev3 scipy pdb2pqr vina==1.2.2
python -m pip install git+https://github.com/Valdes-Tresanco-MS/AutoDockTools_py3
```

Before running scripts from the repository root:

```bash
export PYTHONPATH=".":$PYTHONPATH
```

## Data

This project uses CrossDocked2020. The public dataset files are available from the Koes group file repository:

```text
https://bits.csb.pitt.edu/files/crossdock2020/
```

Place processed data under the paths referenced by the config files, for example:

```text
data/guide/crossdocked_v1.1_rmsd1.0_pocket10
data/guide/crossdocked_pocket10_pose_split_dock_guide.pt
```

The preprocessing scripts are in `scripts/data_preparation/`.

## Training

Train the diffusion backbone:

```bash
python scripts/train_diffusion.py configs/training.yml
```

Train the LIGuide binding-affinity guidance model:

```bash
python scripts/train_liguide.py configs/training_liguide.yml
```

Additional single-property guidance configs are provided:

```bash
python scripts/train_liguide.py configs/training_liguide_qed.yml
python scripts/train_liguide.py configs/training_liguide_sa.yml
```

Training outputs are written to `logs/` by default.

## Sampling

Unguided diffusion sampling for one test-set pocket:

```bash
python scripts/sample_diffusion.py configs/sampling.yml --data_id 0
```

LIGuide-guided sampling for one test-set pocket:

```bash
python scripts/sample_multi_guided_diffusion.py \
  configs/noise_guide_multi/sampling_guided_ba_1.yml \
  --data_id 0 \
  --batch_size 100 \
  --result_path outputs/liguide_ba
```

Batch sampling over the test set:

```bash
bash scripts/batch_sample_multi_guided_diffusion.sh \
  configs/noise_guide_multi/sampling_guided_ba_1.yml \
  liguide_ba
```

Before sampling, update `model.checkpoint` and each `guide_models[*].checkpoint` in the sampling config to point to your trained checkpoint files.

## Evaluation

Evaluate a trained LIGuide checkpoint:

```bash
python scripts/eval_liguide.py --ckpt_path logs/<run_name>/checkpoints/<checkpoint>.pt
```

Evaluate generated molecules:

```bash
python scripts/evaluate_diffusion.py outputs/liguide_ba --docking_mode vina_score --protein_root data/test_set
```

Supported docking modes include `qvina`, `vina_score`, `vina_dock`, and `none`.

## Citation

Citation information will be added after the manuscript is finalized.
