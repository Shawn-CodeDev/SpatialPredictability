<h1 align="center">Spatial Predictability</h1>
<p align="center"><strong>When Do Spatial Relations Become Predictable in Diffusion Models?</strong></p>

<p align="center">
  Song Yan<sup>1</sup> · Wei Zhai<sup>1,*</sup> · Zixun Fang<sup>1,2</sup> · Yawen Shao<sup>1,2</sup><br>
  Chenfeng Wang<sup>1,3</sup> · Tao Zhang<sup>4</sup> · Min Li<sup>5,*</sup> · Zheng-Jun Zha<sup>1</sup>
</p>

<p align="center">
  <sup>1</sup> University of Science and Technology of China · <sup>2</sup> Tongyi Lab, Alibaba Group<br>
  <sup>3</sup> Li Auto Inc. · <sup>4</sup> Huazhong University of Science and Technology<br>
  <sup>5</sup> Xi’an High-tech Research Institute<br>
  <em>* Corresponding authors</em>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.47597v1"><img alt="arXiv 2612.47597" src="https://img.shields.io/badge/arXiv-2612.47597-B33A40?logo=arxiv&amp;logoColor=white"></a>
  <a href="https://arxiv.org/pdf/2612.47597v1"><img alt="Read the paper as a PDF" src="https://img.shields.io/badge/Paper-PDF-38679A"></a>
  <a href="#prompt-sets"><img alt="Explore the two prompt sets" src="https://img.shields.io/badge/Prompts-256_%2B_64-287661"></a>
  <a href="#citation"><img alt="BibTeX citation" src="https://img.shields.io/badge/BibTeX-705783?logo=latex&amp;logoColor=white"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-596472"></a>
</p>

## 📢 News

- **2026-12-31** · Released the [experiment code](spatial/), [tests](tests/) and [two prompt sets](#prompt-sets) for SD3.5-Medium and FLUX.1-dev.
- **2026-12-30** · Submitted the [paper to arXiv](https://arxiv.org/abs/2612.47597v1).

## Abstract

A spatial prediction can improve during denoising for two reasons. The model's internal state may make the final layout easier to predict, or the predictor may have learned a better way to read that state. Training a new predictor at every step changes both at once.

We separate these effects by comparing successful and failed generations of the **same prompt**. We freeze each predictor and test it across denoising steps. We then exchange image and text features between candidates and compare two ways of reading the same attention block. These experiments reveal when predictions improve, which stream distinguishes the candidates, and why a late drop in accuracy can depend on the readout.

<p align="center">
  <a href="https://arxiv.org/html/2612.47597v1#S2.F2"><img width="900" src="https://arxiv.org/html/2612.47597v1/fig2_dog_bear_cat.png" alt="Two seeds place the dog on different sides of the teddy bear while keeping it to the left of the cat. The attention maps trace both relations during denoising."></a>
</p>

**One prompt, two layouts.** Both images put the dog to the left of the cat. Only the top image also places it to the right of the bear. By call 7, the two trajectories already give opposite predictions for the dog–bear relation. [Figure 2](https://arxiv.org/html/2612.47597v1#S2.F2) follows each relation separately.

## Key findings

<p align="center">
  <a href="https://arxiv.org/html/2612.47597v1#S1.F1"><img width="810" src="https://arxiv.org/html/2612.47597v1/fig1_transfer.png" alt="Training calls index the rows and observation calls index the columns. Both models show stronger pair accuracy toward the right of the transfer matrix."></a>
</p>

1. **When does prediction improve?** Follow a row in the [transfer matrix](https://arxiv.org/html/2612.47597v1#S1.F1) to keep the predictor fixed. Moving the observation from call 2 to call 7 improves pair accuracy by **12.14 points on SD3.5-Medium** and **16.70 points on FLUX.1-dev**, averaged over training calls 2–7. Changing the training call has a smaller effect.
2. **Which stream distinguishes two seeds?** Even with identical words, the text keys change as the model processes each candidate. At call 7, we [hold one stream fixed](https://arxiv.org/html/2612.47597v1#S4.T3) using a third seed and vary the other. Text keys give the stronger ranking on SD3.5-Medium, while image queries do so on FLUX.1-dev.
3. **What does a late decline mean?** Local logit contrast asks which noun each image location favors. Projected displacement asks where each noun's attention is centered. On the final FLUX.1-dev call, displacement leads by **19.55 percentage points** on the [same attention block](https://arxiv.org/html/2612.47597v1#S4.T6). A falling score on one readout can coexist with a clear spatial signal in another.

## Prompt sets

| Text dataset | Prompts | Models | Contents |
| --- | ---: | --- | --- |
| [Independent spatial panel](prompts/pools.json) | 256 | SD3.5-Medium and FLUX.1-dev | Target and reference spans, requested direction, four seeds |
| [Additional relations](prompts/relations64.json) | 64 | SD3.5-Medium | Object roles, requested direction, four seeds |

Each prompt has four candidates. **Pair accuracy** compares successes with failures within a prompt, then averages over prompts with both outcomes. **Best-of-four success** counts how often the selected image succeeds across all prompts. Keep the seeds as exact integers when parsing the JSON.

## Quick start

Use Python 3.12. The tests and prompt inspection below run on CPU with the files in this repository.

```bash
git clone https://github.com/Shawn-CodeDev/SpatialPredictability.git
cd SpatialPredictability
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m spatial --help
```

Inspect the first prompt and its four seeds.

```python
import json
from pathlib import Path

panel = json.loads(Path("prompts/pools.json").read_text())
example = panel[0]
print(example["id"], example["prompt"])
print(example["seeds"])
```

## Experiments

The commands below use external experiment records. Run them from the repository root with `python -m spatial` followed by the listed arguments.

| Question | Implementation | Arguments |
| --- | --- | --- |
| How well does a fixed predictor transfer? | [Frozen probes and cross-fitting](spatial/fit.py) | `fit` |
| How sensitive are the estimates to the training set? | [Bootstrap refits](spatial/resampling.py) and [matched subsets](spatial/supervision.py) | `controls bootstrap` or `controls supervision` |
| Which stream carries candidate-specific evidence? | [Query and key exchanges](spatial/exchange.py) | `controls exchange` |
| How does the comparison metric affect ranking? | [Alignment and low-rank probes](spatial/representation.py) | `controls alignment` or `controls bilinear` |
| Does earlier ranking history improve calibration? | [History controls](spatial/history.py) | `controls history` |
| How are the paper tables computed? | [Metrics](spatial/metrics.py) and [verification](spatial/verify.py) | `verify` |

To start from the included prompts and local model weights, use the [capture code](spatial/capture.py) below.

<details>
<summary><strong>Capture one trajectory with local weights</strong></summary>

Use a CUDA device with enough memory to hold the pipeline in bfloat16. Set `SD35M_WEIGHTS` to a local Diffusers directory for SD3.5-Medium.

```bash
python -m pip install -r requirements-models.txt
python -m spatial capture --model sd35m --prompt-id sp000 --candidate 0 --weights "$SD35M_WEIGHTS"
```

The command writes a final image and a spatial trace under `outputs/capture/`. Choose a different candidate or output directory for another run.

</details>

<details>
<summary><strong>Fit probes and verify tables with the archived inputs</strong></summary>

If you have `spatial-readability-inputs.zip`, extract it beside the repository. To use a different location, set `SPATIAL_INPUTS` to the directory containing the archive's `SHA256SUMS`, `data/` and `results/`.

```bash
python -m zipfile -e ../spatial-readability-inputs.zip ..
python -m spatial verify
python -m spatial fit
python -m spatial controls bootstrap
python -m spatial controls supervision
python -m spatial controls history
```

Verification uses saved detection boxes and evaluator scores. It writes a per-cell comparison to `outputs/verify/tables.csv`. Fitting transfers development probes to the independent panel and refits readouts on five prompt folds, keeping all candidates from a prompt together.

Use `--model sd35m` or `--model fluxdev` to run one model. For the MLP, install `requirements-models.txt` and run `python -m spatial fit --readout mlp`.

</details>

<details>
<summary><strong>Run head-level and cross-modal controls with external features</strong></summary>

Extract the feature archive for each model inside the external inputs directory. The image archive is optional and supports the image integrity check.

```bash
python -m zipfile -e ../features-sd35m.zip ../spatial-readability-inputs
python -m spatial fit --readout heads_linear --model sd35m
python -m spatial controls exchange --model sd35m
python -m spatial controls alignment --model sd35m
python -m spatial controls bilinear --model sd35m
```

```bash
python -m zipfile -e ../images-sd35m.zip ../spatial-readability-inputs
python -m spatial images
```

For FLUX.1-dev, substitute `fluxdev` for `sd35m` in the archive names and model arguments.

</details>

## Citation

```bibtex
@article{yan2026spatialpredictability,
  title={When Do Spatial Relations Become Predictable in Diffusion Models?},
  author={Song Yan and Wei Zhai and Zixun Fang and Yawen Shao and Chenfeng Wang and Tao Zhang and Min Li and Zheng-Jun Zha},
  journal={arXiv preprint arXiv:2612.47597},
  year={2026},
  eprint={2612.47597},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.47597v1}
}
```

## License

The experiment code is released under the [MIT License](LICENSE).
