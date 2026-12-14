# Native detail in visual question answering

Evaluation code and paired score replay for *How Automatic Localization Changes the Benefit of Native Image Detail in Visual Question Answering*.

We compare a native crop (N) with a crop made after downsampling the full image to a 448-pixel preview and restoring its dimensions (P). Both use the same box and a 672-pixel display long edge. A separate V*Bench run uses one frozen set of Qwen proposals for two readers. Each invalid proposal stays in the denominator. For the fallback analysis it receives the same G896 full-image answer in both paths.

## Reproduce the main results

Use Python 3.10 or later in an isolated environment. No GPU, benchmark files or credentials are needed for replay.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python reproduce.py
python figure3.py
```

The replay writes results.json and decomposition.json. The plotting script reads the latter and produces localization_gain.png and an SVG. The source image is the resampling unit. For each dataset we resample its image clusters 10,000 times with NumPy seed 20261207. Values in contrast arrays are the point estimate and lower and upper percentile limits in percentage points. Intervals are 95%, except for the Qwen patch and interaction in Table 4 and the predicted N−P and strict N−G896 in Table 5, which use 97.5% limits within their respective two-comparison families.

| Results | Inputs in scores.json |
| --- | --- |
| Tables 1–2 and the Qwen preview sweep | bench |
| Table 3 and crop translation controls | global and shift |
| Table 4 | factorial |
| Table 5 and Figure 3 | automatic and valid |

Q3, Q7 and S2 denote Qwen2.5-VL-3B, Qwen2.5-VL-7B and SmolVLM2-2.2B. Each score string records binary correctness in the same order within its dataset. A one in valid denotes a returned box with usable coordinates. Cluster integers are local indices. V*Bench has 191 questions and 191 image clusters. ZoomBench has 844 eligible questions and 800 clusters. The runs use different settings. Always compare native and preview scores inside the same experiment.

### Automatic localization check

| Reader | Reference N−P | Predicted N−P | Paired change |
| --- | ---: | ---: | ---: |
| Qwen 3B | 7.33 | 3.14 | −4.19 |
| SmolVLM2 | 12.57 | 1.05 | −11.52 |

The two post hoc contributions in Figure 3 both use all 191 questions as the denominator. The 122 valid proposals and 69 failures are mutually exclusive. Variation across future model runs is outside these intervals.

## Image protocol and scope

protocol.py includes dataset readers, crop reconstruction, fixed-field views, the localization prompt, pixel mapping, parsing and scoring. box_shift.py defines deterministic translations. For optional image-level work obtain [V*Bench](https://huggingface.co/datasets/craigwu/vstar_bench/tree/d9ae62c903da0c98336e85c5ee89cd863b04b4da) and [ZoomBench](https://huggingface.co/datasets/inclusionAI/ZoomBench/tree/b788097e57d30510c6877824833234a73bf80d25) from their providers under the applicable terms. The ZoomBench Parquet reader additionally requires pyarrow. Filter out None rows before evaluation.

The repository contains analysis and input preparation code, plus derived binary outcomes. It excludes model serving, original images, question text, reference answers, raw generated text, coordinates, model weights and auxiliary reviewer records. Replay uses existing observations and cannot establish new model predictions or independently validate the original annotations. The optional human visibility audit is outside this public release.

The MIT license applies to the software in this repository. Third-party models and benchmark materials retain their own terms.
