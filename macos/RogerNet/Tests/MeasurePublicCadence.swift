// Measure a visible Studio window against both public movies' actual presentation timestamps.
// Build all app sources with -O -D ROGERNET_UI_BENCHMARK and this file. Run the executable
// with the sample .app path, output .json path, and optional repeat count (default 3).
import AppKit
import AVFoundation
import QuartzCore
import SwiftUI

private let interval = 1.5..<5.5
private let methods: [BallMethod] = [.transformer, .gru, .pinn]

private func micros(_ time: CMTime) -> Int64 {
    time.convertScale(1_000_000, method: .roundHalfAwayFromZero).value
}

private func elapsedMs(_ values: [Double]) -> [Double] {
    zip(values.dropFirst(), values).map { ($0 - $1) * 1_000 }
}

private struct Spread: Codable {
    let median, p95, maximum: Double?

    init(_ values: [Double]) {
        let sorted = values.sorted()
        func quantile(_ q: Double) -> Double? {
            guard !sorted.isEmpty else { return nil }
            return sorted[Int(ceil(q * Double(sorted.count))) - 1]
        }
        median = quantile(0.5)
        p95 = quantile(0.95)
        maximum = sorted.last
    }
}

private struct Run: Encodable {
    let clip: String
    let sourceSHA256: String?
    let repetition: Int
    let sourceFrames, outputUniquePTS, matchedSourceFrames, duplicateSourceMatches: Int
    let maximumMatchedPTSOffsetUs: Int64
    let missingSourcePTSUs, unexpectedOutputPTSUs: [Int64]
    let accessLogDroppedFrameDelta: Int?
    let displayCallbacks, pollSamples, observedForecastBatches: Int
    let cutoffIntervalsMs, displayCallbackGapsMs, videoBufferArrivalGapsMs, pollGapsMs: Spread
    let halfSecondEndpointStepPixels: [String: Spread]
    let visibleWindow, readyVideoLayer: Bool
}

private struct Report: Encodable {
    let chip: String? = {
        var name = [CChar](repeating: 0, count: 256), count = 256
        guard sysctlbyname("machdep.cpu.brand_string", &name, &count, nil, 0) == 0 else { return nil }
        return String(cString: name)
    }()
    let model = "Transformer, GRU and PINN together; half-second look-ahead"
    let os = ProcessInfo.processInfo.operatingSystemVersionString
    let windowPoints = [1190, 730]
    let measuredMovieSeconds = [interval.lowerBound, interval.upperBound]
    let pollTargetHz = 120
    let frameMethod = "Compare distinct AVPlayerItemVideoOutput timestamps to AVAssetReader compressed sample output PTS on the edited movie timeline in [1.5, 5.5) movie seconds. Match each output to the nearest unique source sample within 1100 microseconds. The MP4 timebase is milliseconds and adjacent samples are over 30 ms apart."
    let dropMethod = "AVPlayerItem access-log drop delta when available. Missing field means the local player supplied no counter. The output probe measures decoder delivery. Display-link callbacks measure the window clock; neither proves physical scanout."
    let endpointMethod = "Source-image pixel distance between consecutive observed +0.50 s model endpoints, only for issuance intervals of at most 0.20 s. Changes between issuances describe model revisions."
    let runs: [Run]
}

private func sourcePTS(_ asset: AVAsset) async throws -> Set<Int64> {
    guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw StudioError("Missing video track.") }
    let reader = try AVAssetReader(asset: asset)
    let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
    reader.add(output)
    guard reader.startReading() else { throw StudioError("Could not read source timeline.") }
    var timestamps: Set<Int64> = []
    while let sample = output.copyNextSampleBuffer() {
        let pts = sample.outputPresentationTimeStamp // The MP4 edit list shifts raw media PTS on both clips.
        if sample.totalSampleSize > 0, pts.isNumeric, interval.contains(pts.seconds) { timestamps.insert(micros(pts)) }
    }
    guard reader.status == .completed, !timestamps.isEmpty else { throw StudioError("Incomplete source timeline.") }
    return timestamps
}

@MainActor private final class Probe: NSObject {
    let studio: Studio
    let output = AVPlayerItemVideoOutput(pixelBufferAttributes: nil)
    var arrivals: [(pts: Int64, host: Double)] = []
    var polls: [Double] = []
    var callbacks: [Double] = []
    var endpoints: [(time: Double, positions: [BallMethod: CGPoint])] = []
    private var lastBatchTime: Double?

    init(_ studio: Studio) { self.studio = studio; output.suppressesPlayerRendering = false }

    @objc func tick(_ link: CADisplayLink) {
        if interval.contains(studio.player.currentTime().seconds) { callbacks.append(CACurrentMediaTime()) }
    }

    @objc func poll() {
        let host = CACurrentMediaTime(), itemTime = output.itemTime(forHostTime: host)
        var pts = CMTime.invalid
        if output.hasNewPixelBuffer(forItemTime: itemTime),
           output.copyPixelBuffer(forItemTime: itemTime, itemTimeForDisplay: &pts) != nil,
           pts.isNumeric, interval.contains(pts.seconds) {
            arrivals.append((micros(pts), host))
        }
        guard interval.contains(studio.player.currentTime().seconds) else { return }
        polls.append(host)
        guard let cutoff = studio.issuedCutoff, cutoff != lastBatchTime, interval.contains(cutoff) else { return }
        var positions: [BallMethod: CGPoint] = [:]
        for kind in methods {
            guard let end = studio.path(for: kind).last, end.horizon == 0.5 else { return }
            positions[kind] = CGPoint(x: end.x * studio.size.width, y: end.y * studio.size.height)
        }
        endpoints.append((cutoff, positions))
        lastBatchTime = cutoff
    }
}

@MainActor private final class Bench: NSObject, NSApplicationDelegate {
    var code: Int32 = 0

    func applicationDidFinishLaunching(_ notification: Notification) {
        Task {
            do { try await run() }
            catch { FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8)); code = 1 }
            NSApplication.shared.stop(nil)
            NSApplication.shared.postEvent(NSEvent.otherEvent(with: .applicationDefined, location: .zero,
                modifierFlags: [], timestamp: 0, windowNumber: 0, context: nil, subtype: 0, data1: 0, data2: 0)!, atStart: false)
        }
    }

    private func wait(_ studio: Studio, _ label: String, until test: () -> Bool) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(20))
        while !test() {
            if let error = studio.error { throw StudioError(error) }
            guard ContinuousClock.now < deadline else { throw StudioError("Timed out waiting for " + label) }
            try await Task.sleep(for: .milliseconds(10))
        }
    }

    private func readyVideo(in view: NSView, for player: AVPlayer) -> Bool {
        func hasVideo(_ layer: CALayer?) -> Bool {
            guard let layer else { return false }
            if let movie = layer as? AVPlayerLayer { return movie.player === player && movie.isReadyForDisplay && !movie.videoRect.isEmpty }
            return layer.sublayers?.contains(where: hasVideo) ?? false
        }
        return hasVideo(view.layer) || view.subviews.contains { readyVideo(in: $0, for: player) }
    }

    private func dropped(_ item: AVPlayerItem) -> Int? {
        guard let events = item.accessLog()?.events, !events.isEmpty,
              events.allSatisfy({ $0.numberOfDroppedVideoFrames >= 0 }) else { return nil }
        return events.reduce(0) { $0 + $1.numberOfDroppedVideoFrames }
    }

    private func run() async throws {
        let args = CommandLine.arguments
        guard (3...4).contains(args.count), let repeats = Int(args.count == 4 ? args[3] : "3"), repeats > 0 else {
            throw StudioError("Pass the sample .app, output JSON and optional repeat count.")
        }
        let resources = URL(fileURLWithPath: args[1]).appendingPathComponent("Contents/Resources")
        let out = URL(fileURLWithPath: args[2])
        let studio = Studio(resources: resources, rememberWorkspace: false)
        guard Set(studio.clips.map { $0.url.lastPathComponent }) == ["vina.mp4", "djokovic.mp4"],
              studio.availableMethods == methods else { throw StudioError("Expected the two public movies and three model families.") }
        let host = NSHostingView(rootView: StudioView(studio: studio))
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1190, height: 730),
                              styleMask: [.titled, .resizable], backing: .buffered, defer: false)
        window.contentView = host
        window.ignoresMouseEvents = true
        window.level = .floating
        window.center()
        window.orderFrontRegardless()
        defer { window.orderOut(nil) }
        var runs: [Run] = []
        let clips = studio.clips.sorted { $0.url.lastPathComponent < $1.url.lastPathComponent }
        for repetition in 1...repeats {
            // Alternate clip order to reduce sensitivity to warm caches and transient load.
            for clip in repetition.isMultiple(of: 2) ? Array(clips.reversed()) : clips {
                window.orderFrontRegardless()
                studio.select(clip)
                try await wait(studio, "movie") { studio.ready && !studio.isSeeking && studio.pausedFrame != nil }
                studio.lead = 0.5
                studio.setComparison(true)
                studio.seek(0)
                try await wait(studio, "zero seek") { !studio.isSeeking && studio.time < 0.05 }
                guard let item = studio.player.currentItem else { throw StudioError("Missing player item.") }
                let reference = try await sourcePTS(item.asset)
                let probe = Probe(studio)
                item.add(probe.output)
                let link = host.displayLink(target: probe, selector: #selector(Probe.tick(_:)))
                let timer = Timer(timeInterval: 1.0/120, target: probe, selector: #selector(Probe.poll), userInfo: nil, repeats: true)
                link.add(to: .main, forMode: .common)
                RunLoop.main.add(timer, forMode: .common)
                defer { timer.invalidate(); link.invalidate(); item.remove(probe.output) }
                studio.togglePlayback()
                try await wait(studio, "warmup") { studio.player.currentTime().seconds >= interval.lowerBound }
                let dropsAtStart = dropped(item)
                try await wait(studio, "movie interval") { studio.player.currentTime().seconds >= interval.upperBound }
                let dropsAtEnd = dropped(item)
                // Allow an output PTS just below the upper bound to arrive on the next poll.
                try await wait(studio, "last output buffer") { studio.player.currentTime().seconds >= interval.upperBound + 0.12 }
                studio.pause()
                let outputPTS = Set(probe.arrivals.map(\.pts))
                // The player output and reader may choose opposite ends of a 1 ms timebase tick.
                // Match to source frames one-to-one; every source frame is >30 ms from its neighbor.
                let sourceOrder = reference.sorted()
                let tolerance: Int64 = 1_100
                guard zip(sourceOrder, sourceOrder.dropFirst()).allSatisfy({ $1 - $0 > 2 * tolerance }) else {
                    throw StudioError("Frame timestamps are too close for unambiguous matching.")
                }
                var matches: Set<Int64> = [], unexpected: [Int64] = []
                var largestOffset: Int64 = 0, duplicates = 0
                for (pts, _) in probe.arrivals {
                    guard let closest = sourceOrder.min(by: { abs(pts - $0) < abs(pts - $1) }),
                          abs(pts - closest) <= tolerance else { unexpected.append(pts); continue }
                    if !matches.insert(closest).inserted { duplicates += 1 }
                    largestOffset = max(largestOffset, abs(pts - closest))
                }
                var steps: [String: Spread] = [:]
                for kind in methods {
                    let distances = zip(probe.endpoints, probe.endpoints.dropFirst()).compactMap { a, b -> Double? in
                        guard b.time > a.time, b.time-a.time <= 0.20, let p = a.positions[kind], let q = b.positions[kind] else { return nil }
                        return hypot(q.x-p.x, q.y-p.y)
                    }
                    steps[kind.rawValue] = Spread(distances)
                }
                let delta = dropsAtEnd.flatMap { end in dropsAtStart.map { end - $0 } }
                let run = Run(clip: clip.url.lastPathComponent, sourceSHA256: clip.track?.videoSHA256, repetition: repetition,
                    sourceFrames: reference.count, outputUniquePTS: outputPTS.count,
                    matchedSourceFrames: matches.count, duplicateSourceMatches: duplicates, maximumMatchedPTSOffsetUs: largestOffset,
                    missingSourcePTSUs: reference.subtracting(matches).sorted(),
                    unexpectedOutputPTSUs: unexpected.sorted(),
                    accessLogDroppedFrameDelta: delta, displayCallbacks: probe.callbacks.count, pollSamples: probe.polls.count,
                    observedForecastBatches: probe.endpoints.count, cutoffIntervalsMs: Spread(elapsedMs(probe.endpoints.map(\.time))),
                    displayCallbackGapsMs: Spread(elapsedMs(probe.callbacks)),
                    videoBufferArrivalGapsMs: Spread(elapsedMs(probe.arrivals.map(\.host))),
                    pollGapsMs: Spread(elapsedMs(probe.polls)), halfSecondEndpointStepPixels: steps,
                    visibleWindow: window.occlusionState.contains(.visible), readyVideoLayer: readyVideo(in: host, for: studio.player))
                runs.append(run)
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                try encoder.encode(Report(runs: runs)).write(to: out, options: .atomic)
                guard run.readyVideoLayer, run.visibleWindow, run.observedForecastBatches > 0,
                      run.outputUniquePTS > 0 else { throw StudioError("Incomplete playback sample. Inspect the JSON.") }
                print("\(run.clip) #\(repetition): \(run.outputUniquePTS)/\(run.sourceFrames) distinct output PTS, \(run.displayCallbacks) display callbacks, \(run.observedForecastBatches) forecast batches.")
            }
        }
    }
}

@main enum MeasurePublicCadence {
    @MainActor static func main() {
        let app = NSApplication.shared, bench = Bench()
        app.setActivationPolicy(.accessory)
        app.delegate = bench
        app.run()
        exit(bench.code)
    }
}
