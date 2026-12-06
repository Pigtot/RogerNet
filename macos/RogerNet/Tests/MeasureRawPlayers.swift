// Play whole raw movie imports in a real Studio window and observe each AV/Canvas/pose delivery.
import AppKit
import AVFoundation
import QuartzCore
import SwiftUI

struct RawPath: Codable {
    let anchor: [Double]?
    let tip: [Double]?

    init(_ points: [PlayerPrediction]) {
        anchor = points.first(where: { $0.horizon == 0 }).map { [$0.x, $0.y] }
        tip = points.last(where: { $0.horizon == 3 }).map { [$0.x, $0.y] }
    }
}

struct RawDraw: Codable {
    let host, cutoff: Double
    let near, far: RawPath
}

// One record per call to the production Canvas, including calls that paint no markers.
struct RawPaint: Codable {
    let host: Double
    let media: Double?
    let ball: BallObservation?
    let nearTarget, farTarget: Double?
    let nearLimbs, farLimbs: Int
    var longBallIssue: Double? = nil
    var longBallKnots: Int = 0
    var nearPoseFingerprint: String? = nil
    var farPoseFingerprint: String? = nil
}

// A display-timed layer commits ball geometry independently of the player's pose Canvas.
struct RawBallPaint: Codable {
    let host: Double
    let media: Double?
    let displayedPTS: Double?
    let intendedHost: Double?
    let ball: BallObservation?
}

struct RawPoseEvidence: Codable {
    let t: Double
    let observedNear, observedFar, forecastNear, forecastFar: Bool
    let nearPoseFingerprint, farPoseFingerprint: String?
}

struct RawLayerFigure: Codable {
    let fingerprint: String
    let segments: Int
    let maxGeometryErrorPx: Double
}

struct RawMoviePosePaint: Codable {
    let displayedPTS, host: Double
    let issue: Double?
    let near, far: RawLayerFigure?
    let fromDisplayLink: Bool
}

@MainActor enum RawMovieDriver {
    static var hiddenFrame: ((CMTime) -> Void)?
    static var figuresAreHidden: (() -> Bool)?
    static var targetHost: Double = 0
    static var drivingHidden = false
}

// The QA compiler calls these observational hooks at the production drawing sites.
final class RawCanvasMeter: @unchecked Sendable {
    static let shared = RawCanvasMeter()
    private let lock = NSLock()
    private var frames: [RawDraw] = []
    private var paints: [RawPaint] = []
    private var ballPaints: [RawBallPaint] = []
    private var posePaints: [RawMoviePosePaint] = []
    func recordMoviePoses(_ paint: RawMoviePosePaint) {
        lock.lock(); defer { lock.unlock() }
        posePaints.append(paint)
    }
    func takeMoviePoses() -> [RawMoviePosePaint] {
        lock.lock(); defer { lock.unlock() }
        let previous = posePaints
        posePaints.removeAll(keepingCapacity:true)
        return previous
    }
    func recordBallPaint(_ paint: RawBallPaint) {
        lock.lock(); ballPaints.append(paint); lock.unlock()
    }
    func takeBallPaints() -> [RawBallPaint] {
        lock.lock(); defer { lock.unlock() }
        let previous = ballPaints
        ballPaints.removeAll(keepingCapacity: true)
        return previous
    }
    func recordPaint(_ paint: RawPaint) {
        lock.lock(); paints.append(paint); lock.unlock()
    }
    func takePaints() -> [RawPaint] {
        lock.lock(); defer { lock.unlock() }
        let previous = paints
        paints.removeAll(keepingCapacity: true)
        return previous
    }
    func record(_ cutoff: Double, _ paths: PlayerTrails) {
        let mark = RawDraw(host: CACurrentMediaTime(), cutoff: cutoff,
                           near: RawPath(paths.near), far: RawPath(paths.far))
        lock.lock(); frames.append(mark); lock.unlock()
    }
    func take() -> [RawDraw] {
        lock.lock(); defer { lock.unlock() }
        let previous = frames
        frames.removeAll(keepingCapacity: true)
        return previous
    }
}

private struct Tick: Codable {
    let host, media, cutoff: Double
    let pts: Double?
    let unoccluded: Bool
    let near, far: RawPath
    let scanning, ball: Bool
    let nearPoseIssue, farPoseIssue: Double?
}

@MainActor private final class Probe: NSObject {
    let studio: Studio
    let video = AVPlayerItemVideoOutput(pixelBufferAttributes: nil)
    weak var item: AVPlayerItem?
    var previous: CMTime = .invalid
    var ticks: [Tick] = []
    var displayHosts: [Double] = []
    let driveOccluded: Bool
    weak var window: NSWindow?
    init(_ studio: Studio, window: NSWindow, driveOccluded: Bool) {
        self.studio = studio
        self.window = window
        self.driveOccluded = driveOccluded
        video.suppressesPlayerRendering = false
    }
    func detach() { item?.remove(video); item = nil }
    @objc func display(_ link: CADisplayLink) { displayHosts.append(CACurrentMediaTime()) }
    @objc func sample() {
        if item !== studio.player.currentItem {
            detach()
            item = studio.player.currentItem
            item?.add(video)
            previous = .invalid
        }
        let host = CACurrentMediaTime()
        var frame = CMTime.invalid
        let t = video.itemTime(forHostTime: host)
        var pts: Double?
        if t.isNumeric, video.hasNewPixelBuffer(forItemTime: t),
           video.copyPixelBuffer(forItemTime: t, itemTimeForDisplay: &frame) != nil,
           frame.isNumeric, !previous.isNumeric || CMTimeCompare(previous, frame) != 0 {
            pts = frame.seconds
            previous = frame
            if driveOccluded, let window, !window.occlusionState.contains(.visible) {
                RawMovieDriver.targetHost = host
                RawMovieDriver.drivingHidden = true
                RawMovieDriver.hiddenFrame?(frame)
                RawMovieDriver.drivingHidden = false
            }
        }
        let time = studio.player.currentTime().seconds
        guard time.isFinite else { return }
        let paths = studio.drawnPlayers
        let figure = pts.map { studio.rawQAFigure(at:$0 + 1e-7) }
        ticks.append(Tick(host: host, media: time, cutoff: studio.time, pts: pts,
                          unoccluded: window?.occlusionState.contains(.visible) ?? false,
                          near: RawPath(paths.near), far: RawPath(paths.far), scanning: studio.scanning,
                          ball: studio.ballTrail.last?.horizon == 3,
                          nearPoseIssue:figure?.near, farPoseIssue:figure?.far))
    }
}

private struct Trace: Codable {
    let movie: String
    let duration, fps, width, height, playHost, stopHost, loadSeconds: Double
    let windowWasVisible, windowWasUnoccluded, rawBall, rawPlayers: Bool
    let cuts, displayHosts: [Double]
    let samples: [Tick]
    let canvas: [RawDraw]
    let paints: [RawPaint]
    let predictedPoseLead: Double?
    let requestedBallLead: Double?
    let dedicatedBallPaints: [RawBallPaint]?
    let poseEvidence: [RawPoseEvidence]?
    let poseCuts: [Double]?
    let nativePosePaints: [RawMoviePosePaint]?
    let scannerError: String?
}

private final class RawWindow: NSWindow {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}

@MainActor private final class App: NSObject, NSApplicationDelegate {
    var code: Int32 = 0
    func applicationDidFinishLaunching(_ notification: Notification) {
        Task { @MainActor in
            do { try await measure() }
            catch { FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8)); code = 1 }
            NSApplication.shared.stop(nil)
            NSApplication.shared.postEvent(NSEvent.otherEvent(with: .applicationDefined,
                location: .zero, modifierFlags: [], timestamp: 0, windowNumber: 0, context: nil,
                subtype: 0, data1: 0, data2: 0)!, atStart: false)
        }
    }

    func measure() async throws {
        var args = CommandLine.arguments
        let testPoses = args.contains("--poses")
        let testLongBall = args.contains("--long-ball")
        let driveOccluded = args.contains("--drive-occluded-layer")
        args.removeAll { $0 == "--poses" || $0 == "--long-ball" || $0 == "--drive-occluded-layer" }
        var reviewedModeCheck: URL?
        if let i = args.firstIndex(of:"--pose-modes"), i + 1 < args.count {
            reviewedModeCheck = URL(fileURLWithPath:args[i+1])
            args.removeSubrange(i...i+1)
        }
        guard args.count == 4 else { throw StudioError("Pass a compiled-model folder, movie-only folder and trace destination.") }
        let fm = FileManager.default
        let modelRoot = URL(fileURLWithPath: args[1])
        let movieRoot = URL(fileURLWithPath: args[2])
        let dest = URL(fileURLWithPath: args[3])
        let files = try fm.contentsOfDirectory(at: movieRoot, includingPropertiesForKeys: nil)
        guard !files.isEmpty, files.allSatisfy({ $0.pathExtension.lowercased() == "mp4" }) else {
            throw StudioError("The raw input folder must contain movies exclusively.")
        }
        try fm.createDirectory(at: dest, withIntermediateDirectories: true)
        let studio = Studio(resources: modelRoot, rememberWorkspace: false)
        if testPoses {
            let expected = ["BallRanker.json", "LocalStudy/VideoBallHeatmap.mlmodelc", "LocalStudy/PlayerPoseForecast.mlmodelc"]
            guard expected.allSatisfy({ fm.fileExists(atPath:modelRoot.appendingPathComponent($0).path) }), studio.rawQAEnablePoses() else {
                throw StudioError("The pose benchmark requires the selected private ball and player models.")
            }
        }
        guard studio.clips.isEmpty, studio.availableMethods.contains(.transformer), studio.trackingEnabled, studio.showPlayers
        else { throw StudioError("Need a clean model-only Studio with raw tracking enabled.") }
        let window = RawWindow(contentRect: NSRect(x: 30,y: 25,width: 1190,height: 730),
                               styleMask: [.titled,.resizable], backing: .buffered, defer: false)
        window.ignoresMouseEvents = true
        window.title = "RogerNet · raw tracking measurement"
        let host = NSHostingView(rootView: StudioView(studio: studio))
        window.contentView = host
        window.center()
        window.orderFrontRegardless()
        defer { window.orderOut(nil) }
        if let reviewedModeCheck {
            try await checkModes(studio, window:window, files:files, review:reviewedModeCheck, driveOccluded:driveOccluded)
            return
        }
        for url in files.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            let destFile = dest.appendingPathComponent(url.deletingPathExtension().lastPathComponent + ".json")
            if fm.fileExists(atPath: destFile.path) { continue }
            let loaded = CACurrentMediaTime()
            studio.open(urls: [url])
            while !studio.ready || studio.isSeeking || studio.player.currentItem?.status != .readyToPlay {
                if let issue = studio.error { throw StudioError(issue) }
                guard CACurrentMediaTime()-loaded < 40 else { throw StudioError("Movie import stalled.") }
                try await Task.sleep(for: .milliseconds(15))
            }
            guard let clip = studio.clip, clip.id == url.standardizedFileURL, clip.track == nil, clip.playerTrack == nil,
                  let item = studio.player.currentItem, let video = try await item.asset.loadTracks(withMediaType:.video).first
            else { throw StudioError("A sidecar or incorrect movie reached the raw trial.") }
            if testLongBall, !studio.rawQAEnableLongBall() { throw StudioError("Three-second ball path was not enabled for this raw movie.") }
            let fps = Double(try await video.load(.nominalFrameRate))
            let width = studio.size.width, height = studio.size.height, duration = studio.duration
            let probe = Probe(studio, window: window, driveOccluded: driveOccluded)
            let link = host.displayLink(target: probe, selector: #selector(Probe.display(_:)))
            let timer = Timer(timeInterval: 1/120, target: probe, selector: #selector(Probe.sample), userInfo: nil, repeats: true)
            link.add(to: .main, forMode: .common)
            RunLoop.main.add(timer, forMode: .common)
            _ = RawCanvasMeter.shared.take()
            _ = RawCanvasMeter.shared.takePaints()
            _ = RawCanvasMeter.shared.takeBallPaints()
            _ = RawCanvasMeter.shared.takeMoviePoses()
            let start = CACurrentMediaTime()
            studio.togglePlayback()
            while studio.player.currentTime().seconds < duration - 0.040 {
                if let issue = studio.error { throw StudioError(issue) }
                guard CACurrentMediaTime() - start < duration + 30 else { throw StudioError("Raw playback stalled for " + url.lastPathComponent) }
                try await Task.sleep(for:.milliseconds(35))
            }
            let stop = CACurrentMediaTime()
            timer.invalidate()
            link.invalidate()
            probe.detach()
            let events = RawCanvasMeter.shared.take()
            // Take the live drawing ledger first. Replay the cold scan's actual observations
            // after the timed playback to measure which source samples could produce each figure.
            let paints = RawCanvasMeter.shared.takePaints(), ballPaints = RawCanvasMeter.shared.takeBallPaints()
            let nativePoses = RawCanvasMeter.shared.takeMoviePoses()
            studio.pause()
            let evidence = testPoses ? try await studio.rawQAPoseEvidence() : nil
            let trace = Trace(movie:url.lastPathComponent,duration:duration,fps:fps,width:width,height:height,
                              playHost:start,stopHost:stop,loadSeconds:start-loaded,windowWasVisible:window.isVisible,
                              windowWasUnoccluded:window.occlusionState.contains(.visible),rawBall:clip.track == nil,
                              rawPlayers:clip.playerTrack == nil,cuts:studio.rawQACuts,displayHosts:probe.displayHosts,
                              samples:probe.ticks,canvas:events,paints:paints,
                              predictedPoseLead:testPoses ? 3 : nil,requestedBallLead:testLongBall ? 3 : nil,
                              dedicatedBallPaints:studio.rawQADedicatedBall ? ballPaints : nil,
                              poseEvidence:evidence,poseCuts:testPoses ? studio.rawQAPoseCuts : nil,
                              nativePosePaints:studio.rawQANativePoses ? nativePoses : nil,
                              scannerError:studio.scanIssue)
            try JSONEncoder().encode(trace).write(to: destFile,options:.atomic)
            print("\(url.lastPathComponent)  \(trace.samples.compactMap(\.pts).count) decoded frames  \(events.count) Canvas draws  \(trace.displayHosts.count) display callbacks")
            fflush(stdout)
        }
    }

    private func checkModes(_ studio: Studio, window: NSWindow, files: [URL], review: URL,
                            driveOccluded: Bool) async throws {
#if ROGERNET_MOVIE_POSES
        let track = try TrackFile.read(review)
        guard studio.rawQANativePoses, let movie = files.first(where:{ $0.lastPathComponent == track.movieFile })
        else { throw StudioError("The native mode check requires the reviewed sidecar's actual movie.") }
        studio.setUseReviewedMarks(true)
        studio.select(Clip(url:movie, track:track, origin:"Mode check"))
        let ready = ContinuousClock.now.advanced(by:.seconds(20))
        while !studio.ready || studio.isSeeking || studio.player.currentItem?.status != .readyToPlay {
            guard ContinuousClock.now < ready else { throw StudioError("The mode check could not open its movie.") }
            try await Task.sleep(for:.milliseconds(20))
        }
        let probe = Probe(studio, window:window, driveOccluded:driveOccluded)
        let timer = Timer(timeInterval:1/120,target:probe,selector:#selector(Probe.sample),userInfo:nil,repeats:true)
        RunLoop.main.add(timer,forMode:.common)
        defer { timer.invalidate(); probe.detach(); studio.pause() }
        studio.togglePlayback()
        for mode in ["reviewed ball, forecast figures","reviewed ball, observed figures","ball tracking off, forecast figures"] {
            if mode.hasPrefix("ball tracking off") { studio.setUseReviewedMarks(false); studio.setTracking(false) }
            studio.figureMode = mode.hasSuffix("observed figures") ? .observed : .predicted
            precondition(!studio.usesRawBall || !studio.trackingEnabled)
            _ = RawCanvasMeter.shared.takeMoviePoses()
            var painted = 0
            let until = ContinuousClock.now.advanced(by:.seconds(8))
            while painted < 8 && ContinuousClock.now < until {
                try await Task.sleep(for:.milliseconds(30))
                painted += RawCanvasMeter.shared.takeMoviePoses().filter { ($0.near?.segments ?? 0)>0 && ($0.far?.segments ?? 0)>0 }.count
            }
            guard painted >= 8 else { throw StudioError("Both native figures did not draw for " + mode) }
            print("\(mode): \(painted) checked frame commits with both figures")
        }
        studio.setPlayerPoses(false)
        try await Task.sleep(for:.milliseconds(120))
        guard RawMovieDriver.figuresAreHidden?() == true else { throw StudioError("Turning figures off left a native layer visible.") }
        studio.setPlayerPoses(true)
        studio.pause()
        try await Task.sleep(for:.milliseconds(150))
        guard RawMovieDriver.figuresAreHidden?() == true else { throw StudioError("Pausing left a duplicate live figure.") }
        print("Hiding figures and pausing both cleared the native surfaces.")
#else
        throw StudioError("This archived version predates native movie-layer figures.")
#endif
    }
}

@main enum MeasureRawPlayers {
    @MainActor static func main() {
        let app = NSApplication.shared
        let delegate = App()
        app.setActivationPolicy(.accessory); app.delegate = delegate; app.run()
        exit(delegate.code)
    }
}
