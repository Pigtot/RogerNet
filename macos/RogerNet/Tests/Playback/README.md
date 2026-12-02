# Native match playback and ball detection

The playback tests use reviewed ball marks. The detection test starts with the clean movie alone. These results cover two spectator clips on one Apple M5 Max running macOS 27.2.1.

## Playback with all three forecasts visible

The baseline used RogerNet commit `0b7f583`. The candidate uses the revised ribbon transition and held-frame review. Each trial played seconds 1.5 through 5.5 at normal speed, with Transformer, GRU and PINN forecasts set to half a second and the chart visible. Each build ran three trials per clip. The order alternated between trials.

| Build | Clip | Unique source frames per trial | Forecast batches per trial | 95th-percentile buffer-arrival gap across trials |
| --- | --- | ---: | ---: | ---: |
| Baseline | Viña | 120 of 120 | 48 | 37.4–41.3 ms |
| Baseline | Djokovic | 96 of 96 | 34 | 45.8–50.8 ms |
| Candidate | Viña | 120 of 120 | 48 | 37.1–41.6 ms |
| Candidate | Djokovic | 96 of 96 | 34 | 45.7–50.2 ms |

Each build delivered 648 of 648 expected source frames across the six trials. Every timestamp matched its reference exactly. The test polls a second AVPlayer video output at 120 Hz and matches its timestamps to the MP4’s edited presentation timeline. A display-link callback counts a window update opportunity. It cannot tell whether the physical panel showed a particular video frame. The local movies supplied no AVPlayer presentation-drop counter. The timing ranges overlap across the two builds. [Baseline measurements](baseline.json) · [Candidate measurements](candidate.json)

The model checks for new forecasts about 12 times per second. Viña supported all 48 opportunities in the four-second interval. Djokovic supported 34 because the other windows contained fewer than two visible ball marks in the past second. In both builds, a half-second Transformer endpoint could move about 297 source pixels between nearby issues on Viña and 509 on Djokovic. The candidate fades between the two ribbons for 65 ms while showing the latest issued endpoint at its exact position.

## Raw movie detection

Apple Vision’s trajectory scanner read each full movie once. Afterward, the test checked the movie fingerprint and matched candidate centers to human-reviewed frames by their edited presentation timestamps. The scoring radius was 1% of the image diagonal, or 22.0 pixels for Viña and 14.7 pixels for Djokovic.

| Clip | Movie frames | Reviewed visible / invisible | Candidate frames | Candidates on reviewed visible frames |
| --- | ---: | ---: | ---: | ---: |
| Viña | 357 | 125 / 7 | 0 | 0 of 125 |
| Djokovic | 158 | 33 / 0 | 1 | 0 of 33 |

The single Djokovic candidate fell on an unreviewed frame at 2.377 s. With no candidate on any reviewed visible frame, the test yields zero observed coverage and no matched pixel error. The unreviewed frame leaves the candidate’s accuracy unknown. [Detector output and movie fingerprints](vision-scanner.json)

## Reproduce

From the repository root on an Apple silicon Mac, run these commands after building the sample app. [Native build instructions](../../README.md) The playback benchmark opens a 1190 × 730 point window for each four-second measurement. Run the probes one at a time.

```sh
project=macos/RogerNet
sample_app=build/Public/RogerNet.app
build_probe() {
  xcrun swiftc -O -whole-module-optimization -D ROGERNET_UI_BENCHMARK \
    -swift-version 5 -target arm64-apple-macos14.0 \
    "$1"/RogerNet/*.swift "$1"/RogerNet/Inference/*.swift \
    "$project"/Tests/MeasurePublicCadence.swift -o "$2"
}

baseline_src=$(mktemp -d)
git archive 0b7f583 "$project/RogerNet" | tar -x -C "$baseline_src"
build_probe "$baseline_src/$project" build/measure-baseline
build/measure-baseline "$sample_app" build/cadence-baseline.json
build_probe "$project" build/measure-candidate
build/measure-candidate "$sample_app" build/cadence-candidate.json

xcrun swiftc -O -swift-version 5 -target arm64-apple-macos14.0 \
  "$project"/RogerNet/Clips.swift \
  "$project"/RogerNet/Inference/{BallForecaster,PlayerMotionScanner,VisionBallScanner}.swift \
  "$project"/Tests/Playback/MeasurePublicDetector.swift -o build/measure-detector
build/measure-detector "$sample_app" build/vision-scanner.json
```
