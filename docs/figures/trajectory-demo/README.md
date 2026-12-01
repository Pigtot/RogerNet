# A half-second flight on a simulated court

This example uses the first nominal test window in the saved seed-0 M1 experiment. The simulator launched flight 4 toward the far baseline under gravity and drag. The transformer received 18 noisy ball positions in a 20-frame window. Two observations were missing. The model predicted 25 positions at 0.02-second intervals from the cutoff, the last instant it could observe.

![Grey dots show noisy past points. Coloured forecast dots arc above a singles court and almost cover the dark line of the simulated future ball path.](flight-3d.png)

**Where does the ball go next?** Read the grey dots up to the open diamond at the cutoff. The forecast dots turn from purple to yellow as time advances. They almost cover the true flight on this court-scale view. The dotted lines drop to the ground to show the ball's height. [Vector PDF](flight-3d.pdf)

![A three-row heatmap shows forecast minus truth. Along-court errors are positive at all 25 forecast times, with smaller errors in width and height.](signed-errors.png)

**In which direction did it miss?** Each cell compares the forecast with the true position at the same time. The blue-to-red scale has equal room on either side of zero. At half a second the forecast was 17.3 cm too far downcourt, 1.4 cm toward positive cross-court distance and 2.0 cm too high. This example shows a single shot. [Vector PDF](signed-errors.pdf) · [Experiments across all flights](../../forecast-experiments.md)

## Draw it again

Both figures use the same [45 timestamped rows](flight.csv). A blank group of coordinates means that the observation was missing or that the time belongs to the other side of the cutoff. Coordinates are in metres. The origin is the ground under the middle of the net, with **x** along the court, **y** across it and **z** up. Run this command from the repository root.

```sh
.venv/bin/python docs/figures/trajectory-demo/draw.py
```

To extract the rows again, run the command below on the machine holding the original experiment. The extractor selects the smallest window index in the saved examples before reading errors, checks the flight against the held-out split, and verifies each saved future coordinate against the prediction archive. The archive supplies the full-precision forecast and truth. The example table supplies the times and observed positions. [Source file hashes and seeds](source.json) · [M1 runner](../../../src/rogernet/experiments/m1_synthetic.py)

```sh
.venv/bin/python docs/figures/trajectory-demo/draw.py --from-run runs/m1_synthetic/20261130-224702_seed0
```
