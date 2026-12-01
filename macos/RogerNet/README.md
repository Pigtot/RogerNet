# RogerNet Studio for Mac

Pause a point, choose **Compare models**, and play forward to see which ball forecast came closest. The sample build opens with Juan Mónaco and Carlos Berlocq on clay and includes a second point featuring Novak Djokovic. Both videos and all models run on the Mac.

[Mac preview and Core ML models](https://github.com/Pigtot/RogerNet/releases/tag/studio-preview-v1) · [Watch a match in your browser](../../docs/demos/atp/) · [Footage credits](../../docs/demos/atp/#footage-credits)

![The Mac viewer on the Viña del Mar rally with three held ball forecasts, both players’ projected paths and the observed ball height in the inspector.](studio-preview.png)

At the held one-second target, the transformer missed the visible ball mark by **288 px**, the GRU by **225 px** and the physics-informed network by **221 px**. The screenshot captures the actual Mac viewer on this one play. The Viña footage is by Vicente Alti, and the US Open thumbnail is by JC. The composite screenshot is available under CC BY-SA 2.0 with both creators credited. [Original works and licences](../../docs/demos/atp/#footage-credits) · [Screenshot licence](https://creativecommons.org/licenses/by-sa/2.0/)

## Watch one forecast

1. Open the Viña del Mar match. A translucent ribbon runs from the observed ball through the selected model’s future positions. The player paths start at the feet. Their ends show projected movement in the image.
2. Select **Compare models** in the inspector. The transformer, GRU and physics-informed model each use the observations available at that point. The graph shows predicted height in the camera image as time advances.
3. Choose a look-ahead and select **Hold forecast**. Use **View target frame** to keep the issued forecasts on screen and compare them with the later ball mark when one exists.

| Control | Action |
| --- | --- |
| Space | Pause or play |
| Comma and period | Step one decoded video frame back or forward |
| Left and Right Arrow | Step one second back or forward |
| Playback speed | Choose quarter, half, normal or double speed |
| File → Open Movie | Inspect a local recording and its optional observation files |

The native ball models forecast up to five seconds. A separately trained specialist supplies the transformer's half-second forecast. The near- and far-player paths use a motion rule fitted to past foot positions and a recent recovery position. The recorded two-model demos use a different, short-horizon transformer and GRU, and project player motion for one second. [Network diagrams](../../docs/networks/) · [Half-second training results](../../docs/benchmarks/half-second/) · [Privacy](Privacy.md) · [Training acknowledgements](ThirdPartyNotices.txt)

## Build from source

Use Apple Silicon, macOS 14 or newer, the Apple command-line tools, and the project Python environment. The preview build has a local ad hoc signature. Developer ID signing and Apple notarization remain pending. [Apple distribution signing](https://developer.apple.com/developer-id/)

Download the four portable model packages and extract them in the location used by both the builder and the Xcode project. The download is about half a megabyte.

```sh
mkdir -p outputs/pretrained macos/RogerNet/Models
gh release download studio-preview-v1 --repo Pigtot/RogerNet \
  --pattern rogernet-studio-coreml.zip --dir outputs/pretrained
printf '%s  %s\n' \
  f0bc68e4805b0c18275f988c3317334a6c2ddb96d5dedc2133c8ed9025bddb62 \
  outputs/pretrained/rogernet-studio-coreml.zip | shasum -a 256 -c - && \
  unzip -q outputs/pretrained/rogernet-studio-coreml.zip -d macos/RogerNet/Models
.venv/bin/python scripts/build_macos.py
open build/Public/RogerNet.app
```

To embed the two public excerpts, first fetch the two original recordings using the replay guide. Running the sample builder trims each source at its annotated frame boundaries, checks its timestamps and writes a pair of matching observation files. The native app draws the paths as you play. [Download the two original clips](../../docs/demos/atp/#run-the-replay-live) · [Sample preparation](../../scripts/prepare_public_match_samples.py)

```sh
.venv/bin/python scripts/prepare_public_match_samples.py \
  --source-dir data/raw/http --output outputs/public-match-sample/MatchSample
.venv/bin/python scripts/build_macos.py --samples outputs/public-match-sample/MatchSample
```


## Verify the sample build

This check opens both public matches, loads the three ball models and the half-second specialist, freezes a forecast and steps the video past its target. Use the sample build above and run from the project root.

```sh
xcrun swiftc -D ROGERNET_UI_BENCHMARK -swift-version 5 -O \
  macos/RogerNet/RogerNet/*.swift macos/RogerNet/RogerNet/Inference/*.swift \
  macos/RogerNet/Tests/CheckPublicSamples.swift -o build/check-public-samples
build/check-public-samples build/Public/RogerNet.app
```
