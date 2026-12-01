# Which change helped RogerNet follow the ball?

Imagine seeing three ball marks near the net. The distance from the second mark to the third tells you more if you also know whether they were a tenth of a second apart or half a second apart. We tested two changes that use these past marks. One shows the network how fast the ball moved between successive visible marks. The other lets its final prediction layer read the marks in their original order.

The version with **both changes** gave the lowest average validation error at both forecast times. At half a second, its error fell from **138.8 to 125.8 pixels** compared with RogerNet v1. TSMixer reached 132.9 pixels on the same validation marks.

| What reached the prediction layer | Added local motion? | Learned weights and biases | Near 0.2 s (px) | Near 0.5 s (px) |
| --- | --- | ---: | ---: | ---: |
| RogerNet v1 · one summary | No | 8,932 | 80.9 | 138.8 |
| One summary | Yes | 9,060 | 77.8 | 130.0 |
| Eight ordered slots | No | 10,120 | 79.4 | 133.1 |
| **Eight ordered slots** | **Yes** | **10,248** | **75.9** | **125.8** |
| One summary, larger prediction layer | No | 9,988 | 78.9 | 137.3 |
| TSMixer · mixes time and features | No | 8,386 | 81.0 | 132.9 |

Each number is a mean distance from a forecast to a visible human label, averaged over training seeds 0, 1 and 2. The 38 validation clip groups had 1,520 usable targets near 0.2 seconds and 1,795 near 0.5 seconds. The selected model improved on v1 at both times in all three training runs. The results describe this validation split, which we used to choose the design. [All 36 measurements](validation.csv) · [Selection record](selection.json) · [Held-out benchmark](../README.md)

## How the two changes work

**Local motion.** Every model sees the same four raw values at each mark — its horizontal and vertical offsets from the last visible ball, its visibility flag and its time relative to the pause. For each visible mark, the motion option finds the previous visible mark in the prefix. It divides the change along each axis by the elapsed time. The model gets those two rates, the time gap and a flag showing that the estimate exists. A missing mark, the first visible mark and a zero time gap all produce an empty estimate. The code scales each rate to a fifth of a prefix and caps extreme values in the normalized units. The older and newer model both train on 22,955 windows from 350 clip groups.

**Ordered readout.** A readout is the part of a network that turns its internal representation into a forecast. RogerNet v1 uses a single summary vector from the attention layer. The ordered option takes a vector at each of the eight past slots after attention, reduces it to four numbers and zeros any missing slot. It joins the eight slots from oldest to newest. A learned layer can give each slot a different weight before predicting the two future positions. Comparing the first two rows with the next two rows in the table shows the contribution of each change. The combined version uses 1,316 more learned values than v1, or 14.7%. [PyTorch model](../../../src/rogernet/models/transformer.py) · [MLX model](../../../src/rogernet/models/mlx_models.py)

**Capacity check.** Giving v1 a larger prediction layer on the same single summary reduced half-second error by 1.5 pixels. Reading the eight ordered slots reduced it by 5.8 pixels. When the model already received local motion, adding the ordered readout reduced it by another 4.2 pixels. This supports retaining information from individual marks. The readout also changes where weights and nonlinear operations act, so this experiment alone cannot assign the whole gain to slot order.

## Repeat the study

From the repository root, prepare the pinned RacketVision data used in the main benchmark and run the command below. It opens ball annotations only for the training and validation splits. The change to the data loader still checks all three split ID lists for overlap. Each model starts from scratch with the same optimizer, batch size, random seeds and 25-epoch limit. The validation loss chooses the checkpoint for each run. We chose the model with the lowest mean pixel error across the two horizons and three seeds from the four planned RogerNet combinations. The test measurements were reserved for the frozen choice. [Plan recorded before training](plan.md) · [Study code](../../../src/rogernet/experiments/readout_ablation.py) · [Benchmark settings](../../../configs/forecast_benchmark.yaml)

```bash
.venv/bin/python -m rogernet.experiments.readout_ablation
```

The command prints a folder under `runs/readout_ablation/` with the split IDs, scale factors, resolved settings, per-seed weights, training logs, validation scores and selected configuration.
