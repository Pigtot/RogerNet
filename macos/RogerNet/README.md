# RogerNet Studio for Mac

The source build combines scoring-frame review with held trails, shot bounce estimates and racket timing. The downloadable 1.1.1 preview and its screenshot below predate these additions. Some research controls need local models or annotations.

Pause a point, choose **Compare models**, and play forward to see which ball forecast came closest. The sample build opens with Juan Mónaco and Carlos Berlocq on clay and includes a second point featuring Novak Djokovic. Both videos and all models run on the Mac.

The included rallies use ball and foot positions reviewed frame by frame. In a separate test on the two movies alone, the automatic ball detector returned a position on **0 of 158 frames** where a reviewer had marked a visible ball. On your own movie, pause and use the pen to mark the ball over several frames, or import a matching track. [Playback and tracking measurements](Tests/Playback/)

[Download RogerNet Studio 1.1.1 for Mac](https://github.com/Pigtot/RogerNet/releases/tag/studio-preview-v1.1.1) · [Core ML models](https://github.com/Pigtot/RogerNet/releases/tag/studio-preview-v1) · [Watch a match in your browser](../../docs/demos/atp/) · [Footage credits](../../docs/demos/atp/#footage-credits)

![Three held forecasts on the Viña del Mar rally. A white ring locates the scored ball, both players have projected paths, and the side graph shows how the ball moved.](store/01-held-forecast-mac.png)

The models issued their forecasts at **4.004 s**. One second later, the transformer missed the visible ball mark at **5.005 s** by **288 px**, the GRU by **225 px** and the physics-informed network by **221 px**. The screenshot captures the actual Mac viewer on this play. The Viña footage is by Vicente Alti, and the US Open thumbnail is by JC. The composite screenshot is available under CC BY-SA 2.0 with both creators credited. [Original works and licences](../../docs/demos/atp/#footage-credits) · [Screenshot licence](https://creativecommons.org/licenses/by-sa/2.0/)

## Watch one forecast

1. Open the Viña del Mar match. A translucent ribbon runs from the observed ball through the selected model’s future positions. The player paths start at the feet. Their ends show projected movement in the image.
2. Select **Compare models** in the inspector. The transformer, GRU and physics-informed model each use the observations available at that point. The graph shows predicted height in the camera image as time advances.
3. Choose a look-ahead and select **Hold forecast**, then **Review scoring frame**. A white ring locates the recorded ball mark closest to the target time, within 60 milliseconds and in the same shot. The inspector shows the gap from each model’s endpoint in source-image pixels. **View exact target** takes you to the requested time, even when that frame has no mark.

For a held timed trail, **View exact target** seeks to the requested time. **First frame at or after target** advances to a decoded frame and keeps matching player poses available. **Review scoring frame** searches only the same camera shot and uses human marks. A tracker detection alone cannot supply a score.

Choose **This shot** for bounce review. For timed predictions, you can inspect individual seconds of the held trail and any later racket contacts as they become visible. The forecast stays fixed during review.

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
  --source-dir data/raw/http --output macos/RogerNet/MatchSample
.venv/bin/python scripts/build_macos.py --samples macos/RogerNet/MatchSample
```

The Xcode target reads the same prepared folder. It verifies the movies against their annotations and copies the two excerpts, four observation files and footage credits into the app. An empty folder builds the viewer for imported movies. [App Store preparation](store/)

To make a local Apple Silicon archive for testing in Xcode, run this after preparing the models and samples. The command uses an ad hoc signature.

```sh
xcodebuild archive -project macos/RogerNet/RogerNet.xcodeproj -scheme RogerNet \
  -configuration Release -destination 'generic/platform=macOS' \
  -archivePath build/RogerNet.xcarchive ARCHS=arm64 \
  CODE_SIGN_STYLE=Manual CODE_SIGN_IDENTITY=-
```

### Optional local resources

The download above supplies the four ball models. The command-line builder also includes joint forecasts if you supply `Models/PlayerPoseForecast.mlpackage` under `macos/RogerNet`. Without it, the viewer can still show player paths. The Xcode project builds with the four ball models.

The separate `--local` build expects a private match catalog, court annotations and recordings. These stay outside Git. Use `--samples` with the licensed excerpts for the public demo.

## Verify the sample build

This check opens both public matches, loads the three ball models and the half-second specialist, freezes a forecast and steps the video past its target. Use the sample build above and run from the project root.

```sh
xcrun swiftc -D ROGERNET_UI_BENCHMARK -swift-version 5 -O \
  macos/RogerNet/RogerNet/*.swift macos/RogerNet/RogerNet/Inference/*.swift \
  macos/RogerNet/Tests/CheckPublicSamples.swift -o build/check-public-samples
build/check-public-samples build/Public/RogerNet.app
# To verify the archived models and movies:
build/check-public-samples build/RogerNet.xcarchive/Products/Applications/RogerNet.app
```
