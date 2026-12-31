# ProjectA-IED

Repository to manage all artifacts related to the IED detection project, as part of the Project A course at the Viterbi Faculty of Electrical & Computer Engineering, Technion (SIPL).

The project includes a Streamlit GUI for reviewing candidate interictal epileptiform discharges (IEDs) and saving human annotations.

## Local quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). On macOS, LightGBM also needs the OpenMP runtime (`brew install libomp`). Then run:

```sh
git clone https://github.com/ThePurplePepper/ProjectA-IED.git
cd ProjectA-IED
uv sync
uv run streamlit run app/annotator_gui.py
```

The GUI looks for recordings in `data/` by default and can generate a synthetic sample if none are found.

## Documentation

- [Development and environment setup](docs/development.md) — local and cluster workflows, dependencies, and data hygiene.
- [Annotation GUI guide](docs/gui.md) — data formats, review controls, 3D view, and saved annotations.
- [IED candidate detector](docs/detector.md) — algorithm, parameters, and benchmarks.
- [Model training foundation](docs/training.md) — Lightning DataModule, base model, `scripts/train.py`, and W&B tracking.
