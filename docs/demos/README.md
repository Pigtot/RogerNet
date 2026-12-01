# Watch RogerNet run

## Watch players on a real court

[![The ball and the model’s short forecasts displayed over the 2012 Viña del Mar final.](atp/vina.gif)](atp/vina.mp4)

Follow the ball as Juan Mónaco and Carlos Berlocq play. The live chart beside the court compares two trained models, the transformer and a gated recurrent unit (GRU), using the same past observations. The lavender player paths project the next second from visible foot positions. A square and a diamond show the released model’s +0.20 s and +0.50 s predictions. The smooth Viridis ribbon between the current mark and those two positions is a visual interpolation. A second excerpt shows Novak Djokovic from a spectator’s angle at the US Open. [Viña del Mar final (MP4)](atp/vina.mp4) · [Djokovic at the US Open (MP4)](atp/djokovic.mp4) · [Attribution, licences and frame coordinates](atp/)

## Hold a forecast in the Mac viewer

Open one of the two included spectator clips, choose a look-ahead and select **Hold forecast**. The native Mac viewer plays the video on while the prediction stays put. Its inspector compares a transformer, a GRU and a physics-informed network on the same frame. [Get the Mac preview](../../macos/RogerNet/) · [Source and footage credits](atp/#footage-credits)

## Change the inputs yourself

Move the last observed mark in the notebook and rerun the cell to compare both trained models at two forecast times. In the 3D experiment, try the same launch speed and angle with two different amounts of topspin, then compare the landing points. [Launch the interactive Colab](https://colab.research.google.com/github/Pigtot/RogerNet/blob/main/docs/demos/notebooks/tennis_forecasts.ipynb) · [Preview the notebook](notebooks/tennis_forecasts.ipynb) · [See a saved 3D test flight](../figures/trajectory-demo/) · [Explore the network diagrams](../networks/)

## Where will the next ball mark appear?

![The trained model receives one invented ball position at a time. After one second, it places a square where it expects the next mark. A cross shows its previous guess.](ball-forecast.gif)

The dots follow an invented ball path across a 1920 × 1080 image. Every 0.20 seconds, one more dot reaches the released transformer. The square is its guess for the next dot. When that dot arrives, the clip shows how far the previous guess missed in pixels. [Watch or download the MP4, 8.5 s](ball-forecast.mp4) · [Read the exact inputs and outputs](ball-forecast.csv)

For example, at 1.00 s the model placed the next ball at **(765.54, 509.90)**. At 1.20 s the new dot appeared at **(774.00, 507.20)**, a miss of **8.88 pixels**. The recording holds each update for half a second so you can follow it. Match accuracy is measured on separate held-out clips. [Match results](../forecast-experiments.md)

To see the model make fresh predictions, set up the project on an Apple Silicon Mac and unpack the small `model-v1` release in `outputs/pretrained/model-v1/`. The demo reads the trained weights there. [Setup and download instructions](../pretrained-model.md#download-and-try-it)

```bash
.venv/bin/python -m rogernet.match_view.stream_demo
```

To record the same display and save its numbers, use FFmpeg and run the commands below from the repository root. The last row contains a forecast past the end of the input stream, so its target never appears. [Demo source](../../src/rogernet/match_view/stream_demo.py)

```bash
mkdir -p outputs/demos
.venv/bin/python -m rogernet.match_view.stream_demo \
  --record outputs/demos/ball-forecast.mp4 > outputs/demos/ball-forecast.csv
```

## How do the players move through a simulated rally?

![Two simulated players move and swing as the ball crosses the net. The camera looks along the court, with axes in metres and time in seconds.](simulated-rally.gif)

Follow the ball between the two rackets. Stars mark racket contacts and crosses mark court bounces. The simulator computes the ball's flight, and hand-written movement rules place each player's joints and racket. This replay shows the resulting motion on a court measured in metres. [Watch or download the MP4, 12.8 s](simulated-rally.mp4) · [How the movement works](../motion-and-replay.md#see-a-forehand-and-a-two-handed-backhand)

Run the skeleton demo with seed 0 to recreate this rally. The seed fixes the random choices. The demo takes the first rally in its stream with at least five contacts, a forehand by Player A and a two-handed backhand by Player B. Its full video is saved at `runs/skeleton_synthetic/latest/figures/rally_broadcast.mp4`.

```bash
.venv/bin/python -m rogernet skeleton demo --seed 0 --mp4
```

After recording both demos, this command enlarges the court in the rally video and creates the two looping GitHub previews in `outputs/demos/`. [Encoding script](../../scripts/encode_demo_previews.sh)

```bash
sh scripts/encode_demo_previews.sh
```
