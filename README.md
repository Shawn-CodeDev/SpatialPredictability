# When and How Do Spatial Relations Become Readable in Text-to-Image Diffusion?

Each prompt fixes a target, a reference object and a spatial relation. Four seeds produce four candidates. We compare successes and failures within each prompt, then vary the probe's training call and the denoising call it observes independently.

The repository contains experiment code, tests and two text datasets. The [main panel](prompts/pools.json) contains 256 prompts with role spans and four seeds each. The [additional panel](prompts/relations64.json) contains 64 prompts with object roles, directions and the four SD3.5-Medium seeds used in the analysis. Preserve seeds as exact integers.

## Run the tests

Use Python 3.12 from the repository root. These tests run without any experiment archives. Two additional attention tests run if PyTorch is installed.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m spatial --help
```

## Reproduce the experiments with external inputs

The numeric experiment archives are outside this repository. If you have `spatial-readability-inputs.zip`, extract it beside the repository. It creates `spatial-readability-inputs/` with the numeric inputs, the evaluation records, reference results, a SHA-256 manifest and a dataset guide. To use a different location, set `SPATIAL_INPUTS` to the directory containing that manifest.

```bash
python -m zipfile -e ../spatial-readability-inputs.zip ..
python -m spatial verify
python -m spatial fit
python -m spatial controls bootstrap
python -m spatial controls supervision
python -m spatial controls history
```

`verify` reconstructs outcome labels from saved detection boxes and checks the table statistics at their reported precision. It writes the per-cell comparison to `outputs/verify/tables.csv`. The analysis uses archived external scores. Run with assertions enabled.

`fit` trains the development probes and applies them to the independent panel. It also refits four readouts on five prompt folds and trains the initial-noise control. Each fold keeps all candidates for a prompt together. The temporal matrix has training calls on rows and observation calls on columns. T compares the last and first row means, U compares the last and first column means, and M compares the diagonal and off-diagonal means within the selected window.

Use `--model sd35m` or `--model fluxdev` for one model. Use `--readout` to select a single probe. The three controls above resample training prompts, vary the informative training subset and test whether ranking history improves calibration given the current score margin. Commands write to `outputs/` unless `--out` is supplied.

## Optional features and images

The separate archives `features-sd35m.zip`, `features-fluxdev.zip`, `images-sd35m.zip` and `images-fluxdev.zip` expand inside the external inputs directory. For example, to work with the first model only, run

```bash
python -m zipfile -e ../features-sd35m.zip ../spatial-readability-inputs
python -m zipfile -e ../images-sd35m.zip ../spatial-readability-inputs
python -m spatial images
python -m spatial fit --readout heads_linear --model sd35m
python -m spatial controls exchange --model sd35m
python -m spatial controls alignment --model sd35m
python -m spatial controls bilinear --model sd35m
```

The image check compares each installed PNG against the recorded hash. The feature controls exchange query and key components, align text and image channels, and fit rank-eight bilinear probes. The MLP uses the block features in the numeric archive and PyTorch.

```bash
python -m pip install -r requirements-models.txt
python -m spatial fit --readout mlp
```

## Capture a generation

The `capture` command uses the main text panel directly. Install `requirements-models.txt` and provide local Diffusers weights and a CUDA device that can hold the model in bfloat16. With `SD35M_WEIGHTS` set to the local model directory, run

```bash
python -m spatial capture --model sd35m --prompt-id sp000 --candidate 0 --weights "$SD35M_WEIGHTS"
```

The command saves the final image and the spatial trace under `outputs/capture/`. It does not overwrite an existing candidate. Model revisions for the reference runs are recorded in the external trajectory index.

## Provenance

The development experiments use GenEval position tasks. Model weights and external evaluation tools are separate dependencies.

## License

See the repository’s [MIT license](LICENSE).
