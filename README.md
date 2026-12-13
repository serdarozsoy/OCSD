# Multi-Person Human Motion Forecasting in Complex Scenes

[[Paper]](https://arxiv.org/abs/2608.27039) [[Project page]](https://serdarozsoy.github.io/OCSD-project/)


## Installation

Tested with Python 3.10, PyTorch 2.4.1 and CUDA 12.1.

```bash
conda create -n ocsd python=3.10 -y
conda activate ocsd
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Data

### Humans in Kitchens (HiK)

Download the dataset from the [HiK repository](https://github.com/jutanke/hik) and add the official
test split as `hik_test.json`:

```bash
curl -L -o /path/to/hik/hik_test.json https://raw.githubusercontent.com/jutanke/hik/main/testdata/test.json
```

```
hik/
├── body_models/
├── poses/
├── scenes/
└── hik_test.json
```

### HOI-M3

We use the 49 publicly available living room sequences. The code expects preprocessed files, not
the raw dataset. To build them:

1. Download the `mocap` and `scanned_object` parts of
   [HOI-M3](https://juzezhang.github.io/HOIM3_ProjectPage/).
2. Set up the [NeuralDome Toolbox](https://github.com/Juzezhang/NeuralDome_Toolbox).
3. Copy `data/prepare_hoim3.py` into the toolbox root and run it there:

```bash
python prepare_hoim3.py --raw_dir /path/to/HOI-M3 --out_dir /path/to/hoim3 --prefix livingroom
```

This writes one pose file and one object file per sequence to `/path/to/hoim3`. The test sequences
are listed in `social_diffusion/datasets/hoim3.py`.

### Dataset location

Pass the dataset folders with `--hik_dir` and `--hoim3_dir`, or link them once:

```bash
ln -s /path/to/hik data/hik
ln -s /path/to/hoim3 data/hoim3
```

## Training

```bash
python train.py --setting hik_2s
python train.py --setting hik_10s
python train.py --setting hoim3_2s
```

Checkpoints are written to `output/ocsd_<setting>/`. Earlier checkpoints in that folder are deleted at
the start of a run.

## Pretrained models

Download the checkpoints from the [Releases](../../releases) page and place them into the
`checkpoints` folder.

## Evaluation

Each `predict` script samples 4 futures per test input and stores them in `predictions/`. Sampling
is stochastic, so results vary slightly from run to run. Add `--limit N` to process only the first
`N` test inputs per action (HiK) or per sequence (HOI-M3). To evaluate a model you trained yourself,
add `--ckpt_dir output/ocsd_<setting>`.

### Short-term forecasting on HiK

```bash
python predict.py
python eval_path_pose.py --pred predictions/ocsd_hik_2s.pkl
```

### Short-term forecasting on HOI-M3

```bash
python predict_hoim3.py
python eval_path_pose.py --dataset hoim3 --pred predictions/ocsd_hoim3_2s.pkl
```

### Long-term forecasting on HiK

```bash
python predict.py --setting hik_10s
python eval_ndms.py --pred predictions/ocsd_hik_10s.pkl --n_in 48 --n_out 256
python eval_umwr.py --pred predictions/ocsd_hik_10s.pkl --n_in 48
```

## Visualization

```bash
python visualize.py --pred predictions/ocsd_hik_2s.pkl --action walking --scenarios 0
```

## Citation

```bibtex
@article{ozsoy2026ocsd,
  title   = {Multi-Person Human Motion Forecasting in Complex Scenes},
  author  = {Ozsoy, Serdar and Doorenbos, Lars and Gall, Juergen},
  journal = {arXiv preprint arXiv:2608.27039},
  year    = {2026}
}
```

## Acknowledgements

This code builds on the open-source re-implementation of
[Social Diffusion](https://github.com/jutanke/social_diffusion) and on the
[Humans in Kitchens](https://github.com/jutanke/hik) toolkit.

## License

MIT. See [LICENSE](LICENSE).
