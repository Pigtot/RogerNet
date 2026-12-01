# RogerNet network atlas

The same tennis question can be tackled in different ways. A GRU remembers the ball marks one at a time. A transformer compares marks with one another. A shot mixture model starts at racket contact and estimates several ways the ball might leave. Each drawing follows **one example** from observations at the top to predictions at the bottom. For example, **8 × 4** means eight time slots with four numbers in each. [Print the vector atlas](network-atlas.pdf) · [Redraw the figures](draw.py)

| Question | Networks |
| --- | --- |
| Where will a ball appear in a match image? | [Released v1 transformer](#ball-transformer) · [RogerNet v2](#rogernet-v2) · [Half-second specialist](#half-second-ball-specialist) · [Ball GRU](#ball-gru) · [Racket cross-attention](#ballracket-cross-attention) · [Inverted transformer](#inverted-transformer) · [TSMixer](#tsmixer) |
| Can one model use the rules of flight? | [Free-flight PINN](#continuous-time-flight-pinn) · [Match adapter](#match-pinn-adapter) |
| How can a simulated rally continue? | [Joint transformer](#joint-rally-transformer) · [Joint GRU](#joint-rally-gru) · [Shot mixture](#shot-mixture-network) |
| How fast can this computer train? | [Timing transformer](#timing-transformer) |

## Match ball forecasts

The short-horizon benchmark gives each network up to eight human ball labels from the previous second. The four inputs are horizontal and vertical offsets from the last visible ball, a visibility flag and time relative to the cutoff. Each network predicts offsets from that last ball mark. Rescaling and adding the mark puts its two guesses back in the image, where distances are measured in pixels. [Input preparation](../../src/rogernet/models/features.py) · [Benchmark settings](../../configs/forecast_benchmark.yaml) · [Measured comparison](../benchmarks/)

### Ball transformer

<img src="ball-transformer.png" width="370" alt="Eight ball rows become 32-value tokens. A four-head encoder combines visible marks, and its summary gives two screen positions.">

RogerNet v1 is the released transformer in the ATP match overlays. It turns each mark into a list of numbers called a *token*. Its four attention heads learn which marks to weigh together, and a learned summary token collects their information. A final layer reads this summary to predict both future positions at once. [Match demos](../demos/) · [Released model](../pretrained-model.md) · [M2 configuration](../../configs/m2_racketvision.yaml)

### RogerNet v2

<img src="rogernet-v2.png" width="370" alt="Eight ball marks supply positions and local motion. After attention, the model keeps four values for each mark in time order and predicts two image positions.">

In the revised benchmark model, the change between successive visible marks helps describe the ball's motion. RogerNet v2 calculates horizontal and vertical rates using the time gap and combines this information with the original four features. After attention, the network keeps four values per slot, zeros each missing slot, and joins the eight slots from oldest to newest. Its final layers predict horizontal and vertical offsets at +0.2 and +0.5 seconds. Rescaling and adding the last visible mark gives positions in image pixels. [Benchmark configuration](../../configs/forecast_benchmark.yaml) · [PyTorch](../../src/rogernet/models/transformer.py) · [MLX](../../src/rogernet/models/mlx_models.py)

On the same held-out clips, v2 averaged **78.9 pixels** of error near 0.2 seconds and **131.4 pixels** near 0.5 seconds. The corresponding v1 averages were 85.2 and 143.7 pixels. Each comparison uses the same visible targets and averages over three training seeds. [Benchmark scores](../benchmarks/scores.csv) · [Testing the two design changes](../benchmarks/readout/)

### Half-second ball specialist

<img src="half-second.png" width="370" alt="Eight observed ball and racket rows enter a two-layer transformer. Its summary predicts one image position half a second ahead.">

This specialist combines ball position, visibility and timing with five racket landmarks, absolute image position and recent ball velocity. It predicts one position at +0.5 seconds. The Mac app can use its estimate at that horizon. The two-model spectator videos use the original ball-only transformer. [Input and training code](../../src/rogernet/experiments/half_second.py) · [Measured results](../benchmarks/half-second/)

### Ball GRU

<img src="ball-gru.png" width="370" alt="A gated recurrent unit reads all eight rows in time order and converts the final 32-value memory to two future positions.">

A *gated recurrent unit* (GRU) learns what to keep and what to replace in its memory after each observation. Even when the ball is missing, the row tells it that time has passed. [PyTorch](../../src/rogernet/models/rnn.py) · [MLX](../../src/rogernet/models/mlx_models.py)

### Ball–racket cross-attention

<img src="racket-attention.png" width="370" alt="Separate ball and racket streams meet at cross-attention. Updated ball tokens enter an encoder that predicts two positions.">

Here each ball mark can look up useful racket observations from the observed window. Five racket points supply their relative positions and visibility. Time identifies each racket row. When the racket is missing throughout, the ball tokens pass through with zero update from the racket. [Transformer implementation](../../src/rogernet/models/transformer.py) · [Racket experiment](../../src/rogernet/experiments/m2_racketvision.py)

### Inverted transformer

<img src="inverted-transformer.png" width="370" alt="The eight-by-four table is transposed into four feature histories. Attention mixes those histories and reads the x and y tokens.">

Here one token represents a whole feature history, such as all eight horizontal coordinates. Attention compares the four histories. The output layer reads the tokens for horizontal and vertical position. [PyTorch](../../src/rogernet/models/time_series.py) · [MLX](../../src/rogernet/models/mlx_time_series.py)

### TSMixer

<img src="tsmixer.png" width="370" alt="Four blocks mix eight times within a feature and four features within a time, then read the horizontal and vertical histories.">

TSMixer alternates between two jobs. It combines earlier and later values of each feature, then combines the different features at each time. Four repetitions feed the two output coordinates. [PyTorch](../../src/rogernet/models/time_series.py) · [MLX](../../src/rogernet/models/mlx_time_series.py)

### Direct-forecast variants

| Variant | What changes |
| --- | --- |
| Synthetic ball flight (M1 and M3) | The direct transformer and GRU read **20 × 5** values from 0.4 s of 3D observations and output **25 × 3** offsets over the next 0.5 s. The transformer uses two layers of width 64 and the GRU uses two layers of width 96. Paths are scored in metres. [M1 settings](../../configs/m1_synthetic.yaml) |
| Longer video forecasts | The same direct transformer and GRU output **7 × 2** offsets, for 0.2, 0.5, 1, 2, 3, 4 and 5 s ahead. [Long-horizon settings](../../configs/m2_racketvision_long.yaml) |
| Racket comparison | `--racket-ablation` appends 15 racket features to the ball row. Its control sets the same 15 channels to zero. `--cross-attention` also trains the two-stream version drawn above and its own zero-racket control. [M2 runner](../../src/rogernet/experiments/m2_racketvision.py) |

## Flight physics

### Continuous-time flight PINN

<img src="flight-pinn.png" width="370" alt="A transformer summarizes the observed 3D flight. Its fixed context and a chosen time feed a smooth network predicting position and velocity.">

A physics-informed neural network (PINN) learns the shape of a simulated shot between impacts. It compresses the observed flight into 32 numbers. Given that summary and a time, smooth layers return six scaled values. Restoring their units gives position in metres and velocity in metres per second. Training checks how quickly these values change against gravity and air drag. A paired control switches off the physics penalty with the same network. [Field and derivatives](../../src/rogernet/models/pinn.py) · [M3 settings](../../configs/m3_diagnostics.yaml)

### Match PINN adapter

<img src="match-pinn.png" width="370" alt="An image adapter converts eight rows to a context. A fixed simulation-trained flight field produces four states, then a learned readout predicts seven image endpoints.">

This adapter learns from real image labels while keeping the simulated flight field’s weights fixed. It samples the field at 0, 0.125, 0.25 and 0.5 s and uses those 24 features to forecast seven 2D locations out to 5 s. Its outputs are fractions of image width and height. The single camera supplies no verified 3D ball position. [PyTorch](../../src/rogernet/models/match_pinn.py) · [MLX](../../src/rogernet/models/mlx_match_pinn.py)

## Simulated rallies

The joint models see the ball and both players over the same second. The 11 inputs per frame cover ball xyz, each player’s ground xy, three visibility flags and time. The seven path coordinates are ball xyz and the two players’ xy positions. The simulator lets RogerNet check all seven coordinates in metres. [Features and units](../../src/rogernet/rally/features.py) · [Training settings](../../configs/rally_joint.yaml)

### Joint rally transformer

<img src="rally-transformer.png" width="370" alt="Fifty joint ball-and-player frames enter a three-layer transformer. Its summary branches into path means, spreads and scenario scores.">

One learned summary produces **K** possible continuations covering the next 50 frames. For each scenario it gives a mean path and one spread per moving object at each time. Its final scores determine relative scenario weights. The experiment trains versions with K = 1 and K = 3. [PyTorch](../../src/rogernet/rally/nets_torch.py) · [MLX](../../src/rogernet/rally/nets_mlx.py)

### Joint rally GRU

<img src="rally-gru.png" width="370" alt="A two-layer GRU reads fifty joint frames. Its final state predicts one mean path, separate spreads for three moving objects and one mode score.">

This recurrent comparison sees exactly the same observations and uses the same three output types. Its last memory predicts one continuation (K = 1), so the sole scenario has weight one. [GRU and output heads](../../src/rogernet/rally/nets_torch.py) · [Controlled comparison](../../src/rogernet/rally/joint_experiment.py)

### Shot mixture network

<img src="shot-mixture.png" width="370" alt="Twelve simulated contact features pass through two 128-unit layers. Three output branches specify velocity means, axis spreads and mode weights.">

At racket contact, the model sees the ball position and incoming velocity, both players’ positions and the opponent’s velocity. It learns three bell-shaped distributions over outgoing velocity, each with its own centre, spread along each axis and weight. The rollout chooses a velocity and uses physics to move the ball to the next event. [Mixture network and NumPy inference](../../src/rogernet/rally/shot_model.py) · [Multi-shot rollout](../../src/rogernet/rally/multishot.py)

## Hardware check

### Timing transformer

<img src="timing-transformer.png" width="370" alt="Generated 64-by-16 sequences enter a four-layer transformer; the final row yields six pairs of unitless toy predictions.">

The smoke test uses a known toy answer, half the last row’s first two values repeated six times. The timing command uses the same network to measure training throughput. These outputs carry no tennis units. [Timing model and toy task](../../src/rogernet/bench.py)

## Run the comparisons

From the project root, the first three commands use local RacketVision data. The remaining experiments generate synthetic inputs. [Environment and data setup](../forecast-experiments.md)

```bash
.venv/bin/python -m rogernet.experiments.forecast_benchmark --config configs/forecast_benchmark.yaml
.venv/bin/python -m rogernet run configs/m2_racketvision.yaml --racket-ablation
.venv/bin/python -m rogernet run configs/m2_racketvision.yaml --cross-attention
.venv/bin/python -m rogernet run configs/m3_diagnostics.yaml
.venv/bin/python -m rogernet rally train configs/rally_joint.yaml
.venv/bin/python -m rogernet rally multishot
.venv/bin/python -m rogernet smoke
```

Last position, constant velocity, Kalman filtering, fitted flight physics and handwritten rally rules are comparison methods built from explicit calculations. Pose overlays use platform-provided detections. Apple hardware timing and native export can use alternate implementations of the same learned network. [Ball baselines](../../src/rogernet/models/baselines.py) · [Rally baselines](../../src/rogernet/rally/baselines.py) · [Accelerator comparison](../../src/rogernet/accel.py)
