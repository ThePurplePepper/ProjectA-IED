# ProjectA-IED

Repository to manage all artifacts related to the IED detection project, as part of the Project A course at the Viterbi Faculty of Electrical & Computer Engineering, Technion (SIPL).

---

## Development & Environment Setup

This project supports two workflows:
1. **Remote Development** on the Technion ECE faculty Linux compute cluster (`igum-login1` .. `igum-login10`) via SSH.
2. **Local Development** on a personal machine (Windows / macOS / Linux) using `uv`.

---

### Mode 1: Remote Linux Cluster (SSH)

On the faculty servers, the shared Python environment (`ied_env`), datasets (`data/`), outputs (`outputs/`), and separate repository clones are already configured under `/ugproj/SIPL-prj11074`:

* `/ugproj/SIPL-prj11074/miniforge3/envs/ied_env` — Shared Conda environment (Python 3.11 + CUDA/PyTorch + scientific stack).
* `/ugproj/SIPL-prj11074/repo_yoav` — Yoav's development clone.
* `/ugproj/SIPL-prj11074/repo_yuval` — Yuval's development clone.
* `/ugproj/SIPL-prj11074/repo_main` — Clean `main` clone reserved for running stable Slurm batch jobs.
* `/ugproj/SIPL-prj11074/data` — Shared datasets (excluded from Git).
* `/ugproj/SIPL-prj11074/outputs` — Model checkpoints, logs, and Slurm outputs (excluded from Git).

#### One-Time Setup (For a New Team Member)
If connecting to the cluster for the first time, link your shell to the shared Miniforge installation and register the local package in editable mode:

    /ugproj/SIPL-prj11074/miniforge3/bin/conda init bash
    source ~/.bashrc

    conda activate ied_env
    cd /ugproj/SIPL-prj11074/repo_yuval   # Replace with your repo folder
    git pull origin main
    uv pip install --no-build-isolation --no-deps -e .

#### Daily Remote Workflow
1. Navigate to your personal repository folder and pull the latest changes:

       cd /ugproj/SIPL-prj11074/repo_yoav   # or repo_yuval
       git pull origin main

2. Activate the shared Conda environment:

       conda activate ied_env

   *(Optional)* Add the following lines to your `~/.bashrc` to automate this on every SSH login:

       cd /ugproj/SIPL-prj11074/repo_yoav   # or repo_yuval
       conda activate ied_env
       export UV_CACHE_DIR=/ugproj/SIPL-prj11074/.uv_cache

#### Adding a New Python Dependency (Remote)
Because `ied_env` is shared, installing a package once makes it immediately available to both `repo_yoav` and `repo_yuval` on the cluster. To keep dependency declarations in sync:
1. Install the package into `ied_env`:

       export UV_CACHE_DIR=/ugproj/SIPL-prj11074/.uv_cache
       uv pip install <package-name>

2. Manually add `<package-name>` to the `dependencies` list in `pyproject.toml`, then commit and push that change to Git. `uv.lock` will update the next time `uv lock` or `uv sync` is run locally.

#### Syncing Dependencies Added Locally
When a teammate pushes dependency updates to `pyproject.toml`, pull the changes into your cluster repo and install the project in the shared environment once:

    cd /ugproj/SIPL-prj11074/repo_yoav   # or repo_yuval
    git pull origin main
    conda activate ied_env
    uv pip install --no-build-isolation -e .

#### Updating Production (`repo_main`) Before Slurm Jobs
Always submit heavy training jobs from `repo_main` after merging tested code into `main`:

    cd /ugproj/SIPL-prj11074/repo_main && git pull origin main

---

### Mode 2: Local Development (Windows / macOS / Linux)

To work locally on a personal machine (e.g., for UI/labeling tool development or exploratory analysis):

#### 1. Install `uv` (if not already installed)
* **Windows (PowerShell):**

      powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

* **macOS / Linux:**

      curl -LsSf https://astral.sh/uv/install.sh | sh

#### 2. Clone the Repository & Sync Dependencies

    git clone <YOUR_REPO_URL>
    cd ProjectA-IED
    uv sync

`uv sync` automatically creates a local `.venv` with Python 3.11, reads both `pyproject.toml` and the tracked `uv.lock`, installs the locked dependency versions, and installs `ied_detector` in editable mode. This keeps package versions identical across machines. Use `uv sync --frozen` to strictly enforce `uv.lock` without updating it.

#### Adding a New Python Dependency (Local)
1. Add and install the dependency:

       uv add <package-name>

   This automatically updates both `pyproject.toml` and `uv.lock` and installs the package into `.venv`.

2. Commit and push both `pyproject.toml` and `uv.lock` to Git.

3. The other teammate should pull the changes and sync their environment:

       git pull origin main
       uv sync

   On the remote cluster, pull the changes in `repo_yoav` / `repo_yuval` and run `uv pip install --no-build-isolation -e .` inside `(ied_env)` instead.

#### 3. Activate the Environment / Run Code
* **IDE (PyCharm / VS Code):** Open the `ProjectA-IED` folder; the IDE will automatically detect `.venv` as the project interpreter.
* **Terminal (Windows PowerShell / CMD):**

      .venv\Scripts\activate

* **Terminal (macOS / Linux):**

      source .venv/bin/activate

* **Direct execution without manual activation:**

      uv run python <script.py>

#### 4. Data & Git Hygiene
* Keep all EEG/sEEG data files inside a local `data/` folder (already excluded by `.gitignore`) — never commit raw recordings or model checkpoints (`.pt`, `.ckpt`) to Git.
* Commit and push code changes from your local machine, then run `git pull origin main` in your remote cluster repo (`repo_yoav` / `repo_yuval`) to sync.
---

## IED Annotation GUI

A Streamlit app for reviewing candidate IED events and saving human labels.

    uv run streamlit run app/annotator_gui.py

* **Data:** the app scans the data directory (default `<repo>/data`, changeable in the foldable **📂 Data** sidebar section) recursively for:
  * **BIDS iEEG EDF** – e.g. `data/public_bids/ieeg_ieds_bids/sub-01/ieeg/sub-01_task-sleep_ieeg.edf` (loaded with MNE, shown in µV; `subject_id` = `sub-XX`; `derivatives/` is skipped).
  * **Parquet** – `data/<subject_id>/<recording>.parquet`, *wide* by default (streamed lazily per row group via `ParquetFileRecording` so multi-GB 4096 Hz recordings open in ~120 ms; metadata/aux columns like `sample_index`, `absolute_timestamp_utc`, `DC*` are skipped automatically); *long* (`time`/`channel`/`value`) can be selected under **📂 Data**.
  * If nothing is found, the sidebar offers to generate a synthetic sample recording.
* **Candidates:** choose the source under **🎯 Candidates** in the sidebar:
  * *Suspected IEDs (Multi-Sign Detector)* – unsupervised high-recall Stage-1 proposer combining 5 literature-backed signs (multi-scale Ricker wavelet + 4–45 Hz spike band, 15–60 Hz subband log-TKEO, amplitude × slope, Janca 10–60 Hz log-envelope, and anti-spindle/entropy transient morphology) with continuous multi-channel co-activation and incremental forward scanning. Includes sensitivity presets (`Max Recall 0.55` through `Ultra-Strict 0.85`), a toggleable **📊 Benchmark Stats** panel with fixed BIDS results, and live threshold / sign controls. Full algorithm, parameter reference, and 25-subject benchmark tables: [`docs/detector.md`](docs/detector.md).
  * *Expert annotations (BIDS events)* – marks from `<rec>_events.tsv`, with channels from `derivatives/<rec>_events_interpretation.tsv`; each mark becomes a window centred on it.
  * Custom detectors only need to subclass `ied_detector.displayer.BaseEventDisplayer`.
* **Confidence overview:** for either candidate source, click a timeline bar or select a sortable table row to jump to a loaded event. The table separates expert labels from the current reviewer's labels; detector results cover the scanned range and current filters.
* **Shortcuts & Navigation:** `1` IED · `2` Non-IED · `3` Uncertain (auto-advance, scanning forward automatically on long recordings) · `←` / `→` previous / next · click any channel label on the left y-axis to toggle that trace on/off (scales with zoom) · **Jump to event** retains both active candidates and previously visited/saved events.
* **Views:** the main panel has a **📈 Traces** tab and a **🧠 3D brain** tab (only the open tab is rendered; labelling buttons and shortcuts work in both).
* **Display:** **Highlighted window (s)** controls the duration of the candidate interval; **Context padding ± (s)** adds surrounding signal.
* **3D brain:** a semi-transparent `fsaverage5` pial cortex (~10k vertices / hemisphere) coloured by Destrieux region, plus low-poly hippocampus / amygdala meshes (Harvard-Oxford). Rotate / zoom / pan with the mouse; hover names the region; legend items toggle single regions, and the toggles above the plot hide a hemisphere or the subcortical meshes. The camera persists while navigating candidates.
  * When the recording has coordinates (BIDS `sub-XX_electrodes.tsv` + `*_coordsystem.json`, or a `<stem>_electrodes.tsv` sidecar next to a parquet file), each contact is drawn per shaft (line through its contacts). Hover shows the channel, shaft, MNI x/y/z, Harvard-Oxford region (nearest grey-matter region within 5 mm for white-matter contacts) and hemisphere. Candidate channels are red, larger and labelled; channels shown in the trace viewer are opaque, filtered-out ones faded. In the bipolar montage channels sit at the midpoint of their two contacts; pairs with a contact lacking coordinates are skipped and listed under the plot.
  * **Template caveat:** contacts are in MNI152 (`MNI152Lin`), the cortex is fsaverage (MNI305) moved with FreeSurfer's MNI305→MNI152 affine, and the volumetric atlas is FSL MNI152. Expect a few-mm mismatch: the view is for orientation, not exact patient anatomy (no patient MRIs are available).
* **Spatial channel filters (sidebar):** *Hemisphere* (L/R by the x sign) and *Atlas regions* (only regions that contain contacts) are **intersected** with *Probes / shafts*, and drive both the trace viewer and the 3D highlighting. Channels without coordinates are excluded only while a spatial filter is active. A bipolar channel matches a region if either contact lies in it.
* **No coordinates** (e.g. sub-08, sub-10…sub-15, parquet recordings): the labelled brain still renders with an info message; the spatial filters are disabled and the shaft / channel filters work as before.
* **Brain assets:** on first use nilearn downloads ~30 MB (Destrieux surface atlas, Harvard-Oxford atlases) into `.cache/brain_assets/nilearn_data/` and converts everything to one compact `.cache/brain_assets/brain_assets_v1.npz` (~0.7 MB, git-ignored), later loaded in milliseconds. Delete the folder to rebuild. If the download fails, the 3D tab shows the error with a retry button and the rest of the app keeps working.
* **Output:** labels are written atomically on every action to `outputs/annotations/<subject_id>/<recording>_annotations.tsv`; reopening the app resumes from the first unlabelled event.
