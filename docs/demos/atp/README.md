# Tennis forecasts on real match footage

Start with the Viña del Mar final. Follow the coloured ribbon from the ball, then pause when a player changes direction. The graph beside the video shows where two trained models expect the ball to appear in the same camera view.

| Match | Watch | Inspect the observations and forecasts |
| --- | --- | --- |
| Juan Mónaco and Carlos Berlocq, Viña del Mar final, 2012 · 11.9 s | [Full-size MP4](vina.mp4) | [Ball marks](vina-marks.csv) · [Player marks](vina-players.csv) · [Both models’ predictions](vina.csv) |
| Novak Djokovic, US Open, 2012 · 6.6 s | [Full-size MP4](djokovic.mp4) | [Ball marks](djokovic-marks.csv) · [Player marks](djokovic-players.csv) · [Both models’ predictions](djokovic.csv) |

[![Coloured ball and player paths on the clay court at Viña del Mar, with a running model comparison on the right.](vina.gif)](vina.mp4)

## Read one frame

- **Ball.** The white mark is the latest observed ball position. The transformer predicts the turquoise square at **+0.20 s** and the yellow diamond at **+0.50 s**. The translucent ribbon is a smooth quadratic curve through the observation and those two predictions. Its colour advances with time. Its intermediate positions are interpolated in the camera image.
- **Players.** A lavender path starts at each visible player's estimated foot position and ends in an oval **one second ahead**. A short path means little recent movement. This estimate uses a separate motion rule. It measures direction and speed from that player's recent foot marks and gradually reduces the speed. Occlusions interrupt the track, and two fresh observations are needed to restart it.
- **Two ball models.** The transformer weighs past marks together. The GRU reads them in time order and updates its memory. Both see the same observations. The graph scrolls as the video plays. Height runs from 0% at the bottom of the picture to 100% at the top. The vertical rule marks the current frame. Black marks show observations, green squares show the transformer’s forecasts, and purple triangles show the GRU’s forecasts. [How the networks work](../../networks/)
- **Check a guess.** A pink cross appears when a later visible ball mark can score a previous +0.20 s forecast. The header reports their distance in original image pixels. The replay selects the closest forecast target that is already due and at most 0.06 s old. It leaves unsupported times unscored. [Held-out benchmark on 43 clips](../../benchmarks/)

The two excerpts illustrate what happens from a moving spectator camera. They show image coordinates, including camera motion. A ball can go out of frame, and a return can change its direction between observations. For a court measured in metres, see the separate simulator experiment. [3D trajectory and signed errors](../../figures/trajectory-demo/)

[![Djokovic on the court at 4.68 seconds, with the transformer and GRU projecting different ball heights.](djokovic.gif)](djokovic.mp4)

At **4.68 s** in the Djokovic source, the transformer placed its half-second forecast at **79% of image height** and the GRU placed it at **68%**. The displayed 318.6-pixel miss belongs to a previously issued short forecast. [Inspect this full-size frame](djokovic-frame.png) · [Issued coordinates](djokovic.csv)

## Where the marks came from

The input CSVs give zero-based decoded frame numbers and positions measured from the top left of each original video. The ball centres and the players’ foot positions were checked against the source images. A blank records an uncertain or hidden position. Playback releases observations on their source timestamps. At each forecast instant, the ball models receive up to eight recent marks from the previous second. Later marks first appear when their frame plays. For the recorded MP4s the overlay updates twice per source frame, about 60 Hz for Viña del Mar and 48 Hz for the US Open. Each camera frame is held until its successor arrives. In the output CSV, the first four coordinate fields belong to the transformer and the four fields prefixed with `gru_` belong to the GRU. Horizontal and vertical values are fractions of source-image width and height.

- **Viña del Mar.** The excerpt runs from frame 480 to 836, about 16.02–27.90 s in the 1920 × 1080 source. Colour-based proposals and inspection of the original pixels yielded 125 visible ball centres among 132 sampled frames. Foot marks cover 60 frames, with 25 visible near-player positions and 59 far-player positions. [Ball marks](vina-marks.csv) · [Original video and attribution](https://commons.wikimedia.org/wiki/File:Final_ATP_Vi%C3%B1a_2012_Berlocq_-_Monaco.webm)
- **US Open.** The excerpt runs from frame 29 to 186, about 1.22–7.77 s in the 1280 × 720 source. It includes 33 checked ball centres in three passages. The ball leaves view between passages. Djokovic’s supporting foot or the midpoint between his grounded shoes was visible at 33 sampled times. His opponent stays offscreen. [Ball marks](djokovic-marks.csv) · [Original video and attribution](https://commons.wikimedia.org/wiki/File:2012_US_Open_Djokovic_point.webm)

## Run the replay live

On Apple Silicon, install the project environment and FFmpeg. Download and extract the v1 transformer using the model guide. Then download the GRU from the same training run and check its archive before extracting it. Both sets of weights run locally. [Project setup](../../../AGENTS.md#environment) · [Transformer setup](../../pretrained-model.md#download-and-try-it) · [GRU release](https://github.com/Pigtot/RogerNet/releases/tag/compare-v1)

```sh
gh release download compare-v1 --repo Pigtot/RogerNet \
  --pattern rogernet-ball-gru-v1.zip --dir outputs/pretrained
printf '%s  %s\n' \
  e26ffaba5010fb7408d87800cc93edfda6cf02846f1eef3706a5b8ccf97cb1e1 \
  outputs/pretrained/rogernet-ball-gru-v1.zip | shasum -a 256 -c - && \
  unzip -q outputs/pretrained/rogernet-ball-gru-v1.zip -d outputs/pretrained/gru-v1
.venv/bin/python -m rogernet.match_view.pro_overlay vina --fetch
```

Use **Space** to pause or resume and **Right Arrow** to step forward. Substitute `djokovic` to play the other match. The first fetch downloads the original spectator clip, verifies its hash and records it in the local inventory. To record the synchronized replay and export both models’ numbers, run the command below. You can also change the input ball marks and compare the two networks on a CPU in Colab. [Run the editable notebook](https://colab.research.google.com/github/Pigtot/RogerNet/blob/main/docs/demos/notebooks/tennis_forecasts.ipynb) · [Replay implementation](../../../src/rogernet/match_view/pro_overlay.py)

```sh
.venv/bin/python -m rogernet.match_view.pro_overlay vina --fetch --record outputs/demos/vina.mp4
```

## Footage credits

**Viña del Mar.** Vicente Alti filmed the 2012 ATP final. The RogerNet MP4 and GIF are adaptations licensed under CC BY 3.0. Changes include selecting an excerpt, removing audio, resizing the image and adding forecasts, labels and a chart. [Vicente Alti’s original upload](https://www.youtube.com/watch?v=CfpqcHfTflU) · [Wikimedia Commons source](https://commons.wikimedia.org/wiki/File:Final_ATP_Vi%C3%B1a_2012_Berlocq_-_Monaco.webm) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)

**US Open.** JC filmed Djokovic from the stands. The RogerNet MP4, GIF and still are adaptations licensed under CC BY-SA 2.0. Changes include selecting an excerpt, removing audio, resizing the image and adding forecasts, labels and a chart. [JC’s original on Flickr](https://www.flickr.com/photos/demiace/7863451406) · [Wikimedia Commons source](https://commons.wikimedia.org/wiki/File:2012_US_Open_Djokovic_point.webm) · [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/)

The source manifest records both original files’ timestamps, dimensions, frame rates, checksums and licence links. [Source manifest](sources.json)
