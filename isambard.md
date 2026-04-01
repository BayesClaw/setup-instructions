# Isambard AI Phase 2 (AIP2) Setup

## Login

**Project ID:** `u6hi`

Assumes Clifton authentication is already configured (not covered here).

```bash
ssh u6hi.aip2.isambard
```

## Useful Environment Variables

| Variable | Value | Description |
|----------|-------|-------------|
| `$PROJECTDIR` | `/projects/u6hi` | Shared project directory for results, environments, and data |

All shared environments and results should live under `$PROJECTDIR` so they are accessible to all project members.

## Conda Installation

We use a single shared miniforge install in `$PROJECTDIR` so all project members share the same environments. See the [Isambard Python guide](https://docs.isambard.ac.uk/user-documentation/guides/python/) for background. A license is required for the mainline Anaconda channel, so we use conda-forge via Miniforge.

### One-time install (already done)

```bash
cd $PROJECTDIR
curl --location --remote-name "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3-$(uname)-$(uname -m).sh -p $PROJECTDIR/miniforge3
rm Miniforge3-$(uname)-$(uname -m).sh
```

When prompted:
- Accept the license
- Confirm install location as `$PROJECTDIR/miniforge3`
- Say **no** to updating shell profile (we activate explicitly)

### Activating conda

Any project member can activate the shared conda with:

```bash
source $PROJECTDIR/miniforge3/bin/activate
```

Add this to your `.bashrc` if you want it available on login, or run it manually per session.

## GPU Access

Isambard has NVIDIA GH200 GPUs (Hopper architecture, `aarch64`, CUDA 12.x).

### Interactive GPU session

```bash
srun --partition=gpu --gres=gpu:1 --time=01:00:00 --pty bash
```

### Activating conda on a GPU node

```bash
source $PROJECTDIR/miniforge3/bin/activate
conda activate bayesclaw
```

## Creating the Shared Environment

Run these from an interactive GPU session so you can test immediately.

```bash
source $PROJECTDIR/miniforge3/bin/activate
conda create -n bayesclaw python=3.11 -y
conda activate bayesclaw
pip install jax[cuda12] blackjax
```

### Verify GPU access

```python
python -c "import jax; print(jax.devices())"
```

Should show a CUDA/GPU device. If it falls back to CPU, check `nvidia-smi` and JAX CUDA compatibility.

### Additional packages (to be installed after JAX is confirmed working)

Core stack for BayesClaw work:

```bash
pip install bilby matplotlib numpy scipy h5py astropy
```

Packages to evaluate and install as needed:
- `redback` -- transient light curve fitting
- `gwpy` -- gravitational wave data access
- `pesummary` -- PE result post-processing

### Reproducibility: environment.yml

After installing packages, export a snapshot to the repo:

```bash
conda env export -n bayesclaw --from-history > environment.yml
```

The `--from-history` flag records only explicitly installed packages (not transitive dependencies), keeping it portable. Commit the updated file whenever packages change. To recreate from scratch:

```bash
conda env create -f environment.yml
```

## Protecting the Environment from Agents

Agentic AI systems should be able to *use* the shared environment but not modify it (no `pip install`, `conda install`, etc.). Three approaches, in order of increasing robustness:

### Option 1: File permissions (immediate)

Lock the environment to read-only after setup:

```bash
chmod -R a-w $PROJECTDIR/miniforge3/envs/bayesclaw
```

To update, temporarily unlock:

```bash
chmod -R u+w $PROJECTDIR/miniforge3/envs/bayesclaw
# ... make changes ...
chmod -R a-w $PROJECTDIR/miniforge3/envs/bayesclaw
```

**Limitation:** agents running as your user still have `chmod` access. This is a speed bump, not a hard barrier.

### Option 2: Separate user/group ownership

Have the environment owned by a dedicated user or group, with agents running under a group that only has read+execute. Requires sysadmin involvement on Isambard.

### Option 3: Apptainer/Singularity container (recommended long-term)

Build an immutable container image with the full stack:

```bash
apptainer build bayesclaw.sif bayesclaw.def
```

The image is read-only by design -- nothing can `pip install` into it. Agents run inside the container. Benefits:

- **Immutable:** no accidental or intentional modifications
- **Portable:** same image runs on Isambard, CIT, or any HPC with Apptainer
- **Reproducible:** image is a complete snapshot of the environment

**Plan:** start with Option 1 to get moving, migrate to Option 3 once the environment is stable and the core package list is settled.
