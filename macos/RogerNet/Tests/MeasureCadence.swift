// Measure movie buffers and main-thread display callbacks while the full Studio window plays.
// Build all app Swift sources with -DROGERNET_UI_BENCHMARK and this entry point.
import AppKit
import AVFoundation
import QuartzCore
import SwiftUI

private struct Sample {
    let host, movie, requestedCutoff: Double
    let decodedPTS, deliveredCutoff: Double?
    let ball, near, far, allModels: Bool
    let nearPose, farPose: Bool
}

private struct Delivery {
    let cutoff, playerTime: Double
    let selectedMovie: URL?
    let predictions, visiblePaths: [BallMethod: [ForecastPoint]]
    let players: PlayerTrails
}

private struct Result: Encodable {
    let model, clip: String
    let sourceFPS, elapsed, movieAdvance, decodedFPS: Double
    let decodedFrames, mainThreadSamples, displayCallbacks, overlayUpdates, allTrailsSamples: Int
    let measuredPoseLead: Double?
    let decodedFramesWithNearPose, decodedFramesWithFarPose, decodedFramesWithBothPoses: Int
    let deliveredForecastHz: Double
    let observedCutoffs, eligibleCutoffs, verifiedCutoffs, verifiedWithBothPlayers: Int
    let medianMainThreadGapMs, p95MainThreadGapMs, longestMainThreadGapMs, medianVideoGapMs, longestVideoGapMs: Double?
    let readyLayer, visibleWindow: Bool
}

@MainActor private final class Sampler: NSObject {
    let studio: Studio
    private let output = AVPlayerItemVideoOutput(pixelBufferAttributes: nil)
    private weak var sampledItem: AVPlayerItem?
    var samples: [Sample] = []
    var deliveries: [Delivery] = []
    private(set) var preexistingCutoff: Double?
    private var lastCutoff: Double?
    var displayCallbacks = 0
    var lastPTS: CMTime = .invalid

    init(_ studio: Studio) {
        self.studio = studio
        output.suppressesPlayerRendering = false
    }

    func detach() {
        sampledItem?.remove(output)
        sampledItem = nil
    }

    @objc func displayTick(_ link: CADisplayLink) { displayCallbacks += 1 }

    func beginMeasurement() {
        samples.removeAll(keepingCapacity: true)
        deliveries.removeAll(keepingCapacity: true)
        displayCallbacks = 0
        // A completed warmup batch that stays on screen is not a new delivery.
        preexistingCutoff = studio.issuedCutoff
        lastCutoff = preexistingCutoff
    }

    @objc func sample() {
        let host = CACurrentMediaTime()
        if sampledItem !== studio.player.currentItem {
            detach()
            sampledItem = studio.player.currentItem
            sampledItem?.add(output)
            lastPTS = .invalid
        }
        let time = output.itemTime(forHostTime: host)
        var pts = CMTime.invalid
        var newFrame: Double?
        if output.hasNewPixelBuffer(forItemTime: time),
           output.copyPixelBuffer(forItemTime: time, itemTimeForDisplay: &pts) != nil,
           pts.isNumeric, !lastPTS.isNumeric || CMTimeCompare(pts, lastPTS) != 0 {
            lastPTS = pts
            newFrame = pts.seconds
        }
        let kinds: [BallMethod] = studio.comparingModels ? [.transformer, .gru, .pinn] : [studio.method]
        let players = studio.drawnPlayers
        let allModels = !studio.comparingModels || kinds.allSatisfy { studio.alternatives[$0]?.count == 7 }
        let delivered = studio.points.count == 7 && allModels ? studio.issuedCutoff : nil
        if let cutoff = delivered, cutoff != lastCutoff {
            let values = studio.comparingModels ? studio.alternatives : [studio.method: studio.points]
            let paths = Dictionary(uniqueKeysWithValues: kinds.map {
                ($0, studio.comparingModels ? studio.path(for: $0) : studio.ballTrail)
            })
            deliveries.append(Delivery(cutoff: cutoff, playerTime: studio.time, selectedMovie: studio.clip?.id, predictions: values,
                                       visiblePaths: paths, players: players))
            lastCutoff = cutoff
        }
        let figure = studio.showPlayerPoses ? studio.predictedPose : nil
        samples.append(Sample(host: host, movie: studio.player.currentTime().seconds, requestedCutoff: studio.time,
                              decodedPTS: newFrame,
                              deliveredCutoff: delivered, ball: studio.ballTrail.last?.horizon == 3,
                              near: players.near.last?.horizon == 3, far: players.far.last?.horizon == 3,
                              allModels: allModels, nearPose: figure?.nearPose != nil, farPose: figure?.farPose != nil))
    }
}

@MainActor private final class Bench: NSObject, NSApplicationDelegate {
    var exitCode: Int32 = 0
    private var window: NSWindow?

    func applicationDidFinishLaunching(_ notification: Notification) {
        Task {
            do { try await run() }
            catch { FileHandle.standardError.write(Data("\(error.localizedDescription)\n".utf8)); exitCode = 1 }
            window?.orderOut(nil)
            NSApplication.shared.stop(nil)
            NSApplication.shared.postEvent(NSEvent.otherEvent(with: .applicationDefined,
                location: .zero, modifierFlags: [], timestamp: 0, windowNumber: 0, context: nil,
                subtype: 0, data1: 0, data2: 0)!, atStart: false)
        }
    }

    private func run() async throws {
        let args = CommandLine.arguments
        let options = Set(args.dropFirst(4))
        guard args.count >= 4, options.isSubset(of: ["--compare", "--poses"]) else {
            throw StudioError("Pass the local .app, clip stem, output folder and optional --compare and --poses.")
        }
        let compare = options.contains("--compare"), poses = options.contains("--poses")
        let root = URL(fileURLWithPath: args[1]).appendingPathComponent("Contents/Resources")
        let folder = URL(fileURLWithPath: args[3], isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let studio = Studio(resources: root, rememberWorkspace: false)
        guard let clip = studio.clips.first(where: { $0.url.deletingPathExtension().lastPathComponent == args[2] }),
              let track = clip.track else { throw StudioError("The requested local clip is missing.") }
        let dimensions = NSRect(x: 20, y: 20, width: 1190, height: 730)
        let window = MeasurementWindow(contentRect: dimensions, styleMask: [.titled, .closable, .resizable],
                              backing: .buffered, defer: false)
        self.window = window
        window.title = "RogerNet · playback measurement"
        let host = NSHostingView(rootView: StudioView(studio: studio))
        window.contentView = host
        window.center()
        // Keep the real full app visible, while leaving the keyboard and mouse with their owner.
        window.ignoresMouseEvents = true
        window.orderFrontRegardless()
        studio.select(clip)
        if poses {
            studio.inspectorSubject = .players
            studio.poseLead = 3
            studio.figureMode = .predicted
            studio.setPlayerPoses(true)
        }
        try await wait(studio, "movie readiness") { studio.ready && !studio.isSeeking &&
            studio.player.currentItem?.status == .readyToPlay }
        guard let item = studio.player.currentItem,
              let video = try await item.asset.loadTracks(withMediaType: .video).first else {
            throw StudioError("AVPlayer did not load the actual movie.")
        }
        let fps = Double(try await video.load(.nominalFrameRate))
        let initial = min(max(2,track.startTime),track.duration - 8)
        var results: [Result] = []
        for method in compare ? [.transformer] : [BallMethod.transformer, .gru, .pinn] {
            guard studio.availableMethods.contains(method) else { throw StudioError("Missing \(method.rawValue)") }
            studio.pause()
            studio.selectMethod(method)
            studio.setComparison(compare)
            studio.seek(initial)
            try await wait(studio,"seek") { !studio.isSeeking && abs(studio.time-initial)<0.05 }
            guard studio.clip?.id == clip.id else { throw StudioError("The selected movie changed during setup.") }
            let probe = Sampler(studio)
            let link = host.displayLink(target: probe, selector: #selector(Sampler.displayTick(_:)))
            link.add(to: .main, forMode: .common)
            // A screen that has gone to sleep can suspend CADisplayLink callbacks while
            // AVFoundation and the application's main run loop are both still advancing.
            let timer = Timer(timeInterval: 1/120, target: probe, selector: #selector(Sampler.sample), userInfo: nil, repeats: true)
            RunLoop.main.add(timer, forMode: .common)
            defer { link.invalidate(); timer.invalidate(); probe.detach() }
            studio.togglePlayback()
            // Consume buffers during warmup too: the secondary output stays attached throughout.
            try await wait(studio,"the first decoded second") { studio.isPlaying && studio.time > initial + 0.9 }
            guard studio.clip?.id == clip.id else { throw StudioError("The selected movie changed during warmup.") }
            probe.beginMeasurement()
            try await Task.sleep(for: .seconds(5))
            link.invalidate()
            timer.invalidate()
            studio.pause()
            let s = probe.samples
            guard let first = s.first, let last = s.last, s.count > 1 else {
                throw StudioError("No main run-loop samples. Window visibility=\(window.isVisible).")
            }
            let elapsed = last.host - first.host
            let frameTimes = s.filter { $0.decodedPTS != nil }.map(\.host)
            func gaps(_ times: [Double]) -> [Double] {
                zip(times.dropFirst(), times).map { ($0-$1)*1000 }.sorted()
            }
            func percentile(_ a: [Double], _ fraction: Double) -> Double? {
                guard !a.isEmpty else { return nil }
                return a[Int((Double(a.count-1)*fraction).rounded())]
            }
            let callbacks = gaps(s.map(\.host)), videoGaps = gaps(frameTimes)
            func hasSurface(_ layer: CALayer?) -> Bool {
                guard let layer else { return false }
                if let av = layer as? AVPlayerLayer { return av.player === studio.player && av.isReadyForDisplay && !av.bounds.isEmpty }
                return (layer.sublayers ?? []).contains(where: hasSurface)
            }
            func hasView(_ view: NSView) -> Bool {
                hasSurface(view.layer) || view.subviews.contains(where: hasView)
            }
            let delivered = probe.deliveries
            let verifiedWithBoth = try verify(delivered, clip: clip, resources: root)
            let cuts = (track.cuts + (clip.playerTrack?.cuts ?? [])).sorted()
            // Both counts exclude the cutoff already on screen at the start of measurement.
            let observed = Set(s.map(\.requestedCutoff)).union(delivered.map(\.cutoff))
                .subtracting([probe.preexistingCutoff].compactMap { $0 })
            let eligible = observed.filter {
                let cutoff = $0
                let sceneStart = cuts.last { $0 <= cutoff } ?? 0
                return BallForecaster.inputRows(at: cutoff, observations: track.observations, sceneStart: sceneStart) != nil
            }
            let label = compare ? "Compare" : method.rawValue
            let result = Result(model: label, clip: clip.url.lastPathComponent,
                                sourceFPS: fps, elapsed: elapsed, movieAdvance: last.movie-first.movie,
                                decodedFPS: Double(frameTimes.count)/elapsed, decodedFrames: frameTimes.count,
                                mainThreadSamples: s.count, displayCallbacks: probe.displayCallbacks,
                                overlayUpdates: delivered.count,
                                allTrailsSamples: s.filter { $0.ball && $0.near && $0.far && $0.allModels }.count,
                                measuredPoseLead: poses ? studio.poseLead : nil,
                                decodedFramesWithNearPose: s.filter { $0.decodedPTS != nil && $0.nearPose }.count,
                                decodedFramesWithFarPose: s.filter { $0.decodedPTS != nil && $0.farPose }.count,
                                decodedFramesWithBothPoses: s.filter { $0.decodedPTS != nil && $0.nearPose && $0.farPose }.count,
                                deliveredForecastHz: Double(delivered.count) / elapsed,
                                observedCutoffs: observed.count, eligibleCutoffs: eligible.count,
                                verifiedCutoffs: delivered.count, verifiedWithBothPlayers: verifiedWithBoth,
                                medianMainThreadGapMs: percentile(callbacks,0.5), p95MainThreadGapMs: percentile(callbacks,0.95),
                                longestMainThreadGapMs: callbacks.last, medianVideoGapMs: percentile(videoGaps,0.5),
                                longestVideoGapMs: videoGaps.last, readyLayer: hasView(host),
                                visibleWindow: window.isVisible && window.occlusionState.contains(.visible))
            let csv = "host_s,playhead_s,requested_cutoff_s,new_frame_pts_s,delivered_cutoff_s,ball,near,far,model_set_present\n" +
                s.map { row in
                    [String(row.host-first.host), String(row.movie), String(row.requestedCutoff), row.decodedPTS.map { String($0) } ?? "",
                     row.deliveredCutoff.map { String($0) } ?? "", row.ball ? "1":"0", row.near ? "1":"0",
                     row.far ? "1":"0", row.allModels ? "1":"0"].joined(separator:",")
                }.joined(separator:"\n")
            try csv.write(to: folder.appendingPathComponent(label + ".csv"), atomically:true, encoding:.utf8)
            results.append(result)
            let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys,.prettyPrinted]
            try encoder.encode(results).write(to: folder.appendingPathComponent("cadence.json"), options:.atomic)
            guard result.readyLayer, window.isVisible, result.decodedFrames > 1, result.movieAdvance > 1,
                  result.verifiedCutoffs > 1, result.verifiedWithBothPlayers > 1 else {
                throw StudioError("Incomplete displayed video or overlays for \(result.model). See cadence.json.")
            }
            print("\(result.model): \(result.decodedFrames) unique decoded frames, \(result.verifiedCutoffs) verified forecast cutoffs, \(result.mainThreadSamples) run-loop samples, \(result.displayCallbacks) display callbacks in \(elapsed)s.")
        }
    }

    // Replay the emitted values only after stopping the measurement. This checks the exact
    // output for each model at the same prefix while keeping reference inference off the timer.
    private func verify(_ deliveries: [Delivery], clip: Clip, resources: URL) throws -> Int {
        guard let track = clip.track, let poses = clip.playerTrack else { throw StudioError("Missing source tracks.") }
        func modelURL(_ name: String) throws -> URL {
            let urls = [resources.appendingPathComponent("LocalStudy"), resources].map {
                $0.appendingPathComponent(name + ".mlmodelc")
            }
            guard let url = urls.first(where: { FileManager.default.fileExists(atPath: $0.path) }) else {
                throw StudioError("Missing comparison reference " + name)
            }
            return url
        }
        let kinds = Set(deliveries.flatMap { $0.predictions.keys })
        let refs = try Dictionary(uniqueKeysWithValues: kinds.map {
            ($0, try BallForecaster(modelURL: modelURL($0.resource!)))
        })
        let half = try kinds.contains(.transformer) ? HalfSecondForecaster(modelURL: modelURL("HalfSecondForecast")) : nil
        let cuts = (track.cuts + poses.cuts).sorted()
        var both = 0
        for item in deliveries {
            guard item.selectedMovie == clip.id else {
                throw StudioError("The selected movie changed from \(clip.id.lastPathComponent) to \(item.selectedMovie?.lastPathComponent ?? "none") during the measurement.")
            }
            let scene = cuts.last { $0 <= item.cutoff } ?? 0
            for (kind, ref) in refs {
                var expected = try ref.predict(at: item.cutoff, observations: track.observations, sceneStart: scene)
                if kind == .transformer, let half, let i = expected.firstIndex(where: { $0.horizon == 0.5 }),
                   let point = try half.predict(at: item.cutoff, observations: track.observations, sceneStart: scene) {
                    expected[i] = point
                }
                let latest = track.observations.recent(at: item.cutoff, since: scene).last
                guard expected.count == 7,
                      expected == item.predictions[kind] else {
                    throw StudioError("Delivered \(kind.rawValue) output differs at cutoff \(item.cutoff): expected \(expected), received \(item.predictions[kind] ?? []).")
                }
                var anchor: [ForecastPoint] = []
                if let latest, item.cutoff - latest.time <= 0.4, let x = latest.x, let y = latest.y {
                    anchor = [ForecastPoint(horizon: 0, x: x, y: y)]
                }
                let path = anchor + expected.filter { $0.horizon <= 3 }
                guard path == item.visiblePaths[kind] else {
                    throw StudioError("Displayed \(kind.rawValue) path differs at cutoff \(item.cutoff): expected \(path), received \(item.visiblePaths[kind] ?? []).")
                }
            }
            let activeScene = cuts.last { $0 <= item.playerTime } ?? 0
            let expected = PlayerMotion.forecast(at: item.playerTime, observations: poses.observations, sceneStart: activeScene)
            guard expected.near == item.players.near.filter({ $0.horizon > 0 }),
                  expected.far == item.players.far.filter({ $0.horizon > 0 }) else {
                throw StudioError("Displayed player paths disagree with the observed prefix.")
            }
            if expected.near.last?.horizon == 3 && expected.far.last?.horizon == 3 { both += 1 }
        }
        return both
    }

    private func wait(_ studio: Studio, _ action: String, test: () -> Bool) async throws {
        let until = ContinuousClock.now.advanced(by:.seconds(40))
        while !test() {
            if let message = studio.error { throw StudioError(message) }
            if ContinuousClock.now >= until {
                let item = studio.player.currentItem
                let clock = item?.timebase.map { CMTimebaseGetEffectiveRate($0) } ?? -1
                let audio = item?.tracks.filter { $0.assetTrack?.mediaType == .audio }.map(\.isEnabled) ?? []
                throw StudioError("Timed out waiting for \(action). Player t=\(studio.player.currentTime().seconds), studio t=\(studio.time), rate=\(studio.player.rate), status=\(studio.player.timeControlStatus.rawValue), wanted=\(studio.isPlaying), seeking=\(studio.isSeeking), timebase=\(clock), audio=\(audio), buffer=\(item?.loadedTimeRanges ?? []).")
            }
            try await Task.sleep(for:.milliseconds(15))
        }
    }
}

private final class MeasurementWindow: NSWindow {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}

@main enum MeasureCadence {
    @MainActor static func main() {
        let app = NSApplication.shared
        let bench = Bench()
        app.setActivationPolicy(.accessory)
        app.delegate = bench
        app.run()
        exit(bench.exitCode)
    }
}
