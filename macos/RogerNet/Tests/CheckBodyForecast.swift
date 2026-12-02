// Check the Body Forecast: Swift + Core ML against PyTorch, then Vision on the two public samples.
//
//   1. Parity: replay BodyForecastFixture.json (held-out mocap windows turned to a random heading)
//      through the Swift input code and the bundled Core ML model; compare with PyTorch.
//   2. Vision: for both players in both public samples, forecast from cutoffs every 0.5 s, then
//      read the next second. Score against Vision's own reading (an estimate, not mocap) and
//      against "the body stays as it is" (the zero-velocity baseline), measured the same way.
//      Checks the axes: Vision's raw left hip maps to +y (its documented frame), and after the hip
//      frame the knees sit in front of the hip–ankle line (people bend their knees forwards).
// Build and run from macos/RogerNet (see README):
//   xcrun swiftc -D ROGERNET_UI_BENCHMARK -swift-version 5 -O RogerNet/*.swift RogerNet/Inference/*.swift \
//     Tests/CheckBodyForecast.swift -o ../../build/check-body-forecast
//   ../../build/check-body-forecast ../../build/Public/RogerNet.app Tests/BodyForecastFixture.json
import Foundation
import simd

private struct Fixture: Decodable {
    struct Case: Decodable {
        let history_m: [[[Double]]]
        let forecast_m: [[[Double]]]
    }
    let joints: [String]
    let cases: [Case]
}

private func poses(_ a: [[[Double]]]) -> [BodyPose] { a.map { $0.map { SIMD3($0[0], $0[1], $0[2]) } } }

@main enum CheckBodyForecast {
    static func main() async throws {
        guard CommandLine.arguments.count == 3 else { throw StudioError("Pass the built RogerNet.app and the fixture JSON.") }
        let resources = URL(fileURLWithPath: CommandLine.arguments[1]).appendingPathComponent("Contents/Resources")
        let forecaster = try BodyForecaster(modelURL: resources.appendingPathComponent("BodyForecast.mlmodelc"))

        // --- 1. Parity with PyTorch ---
        let fixture = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[2])))
        guard fixture.joints == BodySkeleton.names else { throw StudioError("Joint order differs from Python.") }
        var worst = 0.0
        for c in fixture.cases {
            let f = try forecaster.forecast(history: poses(c.history_m), cutoff: 0)
            for (p, q) in zip(f.frames, poses(c.forecast_m)) {
                for (a, b) in zip(p, q) { worst = max(worst, simd_reduce_max(simd_abs(a - b))) }
            }
        }
        print(String(format: "parity: %d held-out windows, largest Swift/Core ML vs PyTorch gap %.4f mm", fixture.cases.count, worst * 1000))
        guard worst < 0.0005 else { throw StudioError("Swift forecast differs from PyTorch by more than 0.5 mm.") }

        // --- 2. Vision on the public samples ---
        let studio = await Studio(resources: resources, rememberWorkspace: false)
        let clips = await studio.clips
        guard !clips.isEmpty else { throw StudioError("Build with --samples to check Vision on the public clips.") }
        let horizons = BodyForecastModel.horizons
        var net = [Double: [Double]](), still = [Double: [Double]]()
        var found = 0, frames = 0, footless = 0, tried = 0, issued = 0, leftOnPlusY = 0, kneesForward = 0, checked = 0
        for clip in clips {
            guard let feet = clip.playerTrack?.observations, let track = clip.track else { continue }
            let last = min(track.duration, feet.last?.t ?? 0) - 1.1
            for side in CourtSide.allCases {
                var cutoff = max(track.startTime, feet.first?.t ?? 0) + 1.1
                while cutoff <= last {
                    defer { cutoff += 0.5 }
                    tried += 1
                    let before = try await BodyPoseScanner.scan(movie: clip.url, from: cutoff - 1.04, to: cutoff, side: side, feet: feet)
                    found += before.samples.count
                    frames += before.frames
                    footless += before.footless
                    for s in before.samples {
                        let p = BodyForecaster.hipFrame(s.pose)
                        checked += 1
                        if s.pose[BodySkeleton.leftHip].y > s.pose[BodySkeleton.rightHip].y { leftOnPlusY += 1 }
                        let knees = [(4, 5, 6), (1, 2, 3)].map { hip, knee, ankle in p[knee].x - (p[hip].x + p[ankle].x) / 2 }
                        if knees.reduce(0, +) > 0 { kneesForward += 1 }
                    }
                    guard let history = BodyPoseScanner.resample(before.samples, endingAt: cutoff) else { continue }
                    let forecast = try forecaster.forecast(history: history, cutoff: cutoff)
                    issued += 1
                    // The forecast is stored above; only now read the next second.
                    let after = try await BodyPoseScanner.scan(movie: clip.url, from: cutoff, to: cutoff + 1.02, side: side, feet: feet)
                    for h in horizons {
                        guard let seen = BodyPoseScanner.measured(after.samples, at: cutoff + h), let guess = forecast.pose(after: h) else { continue }
                        net[h, default: []].append(BodySkeleton.shapeError(guess, seen))
                        still[h, default: []].append(BodySkeleton.shapeError(forecast.observed, seen))
                    }
                }
            }
        }
        print(String(format: "vision: player found in %d of %d decoded frames (%.0f%%); %d frames had no foot position; %d of %d cutoffs had a complete second",
                     found, frames, 100 * Double(found) / Double(max(frames, 1)), footless, issued, tried))
        print(String(format: "axes: raw left hip on +y in %d of %d poses; knees in front of the hip-ankle line in %d", leftOnPlusY, checked, kneesForward))
        for h in horizons {
            let a = net[h] ?? [], b = still[h] ?? []
            let mean = { (v: [Double]) in v.reduce(0, +) / Double(max(v.count, 1)) }
            print(String(format: "+%.1f s: forecast %.0f mm, body stays still %.0f mm (vs Vision's reading, n = %d)", h, mean(a), mean(b), a.count))
        }
        guard issued > 0, leftOnPlusY == checked else { throw StudioError("Vision check failed.") }
    }
}
