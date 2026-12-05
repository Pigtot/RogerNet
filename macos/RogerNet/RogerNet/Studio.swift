// Coordinate movie playback, scoped file access, past-only inputs, and on-device forecasts.
import AppKit
import AVFoundation
import SwiftUI
import UniformTypeIdentifiers

struct HeldForecast {
    let at: Double
    let point: ForecastPoint
    let ball: [ForecastPoint]
    let players: PlayerTrails
    let alternatives: [BallMethod: [ForecastPoint]]
}

private struct ForecastRequest {
    let cutoff: Double
    let sceneStart: Double
    let observations: [BallObservation]
    let methods: Set<BallMethod>
    let generation: Int
}

private struct ScoringReview {
    let destination: CMTime
    let mark: BallObservation?
}

@MainActor
final class Studio: ObservableObject {
    static let leads: [Double] = [0.2, 0.5, 1, 2, 3, 4, 5]
    static let scoringTolerance = 0.06
    let player = AVPlayer()
    @Published var query = ""
    @Published var muted = true {
        didSet {
            guard oldValue != muted else { return }
            let playing = isPlaying
            configureSound()
            if playing { startPlayback() }
        }
    }
    @Published private(set) var audioClockUnavailable = false
    private var audioClockCheck: Task<Void, Never>?
    private var mutedAudioTracks: [AVPlayerItemTrack] = []
    private var specialist: HalfSecondForecaster?
    private var hasBundledTransformer = true
    var usesSpecialist: Bool { method == .transformer && hasBundledTransformer && specialist != nil }
    @Published var clips: [Clip] = []
    @Published private(set) var clip: Clip?
    @Published private(set) var time = 0.0
    @Published private(set) var duration = 0.0
    @Published private(set) var size = CGSize(width: 16, height: 9)
    @Published private(set) var isPlaying = false
    @Published private(set) var isSeeking = false
    @Published private(set) var ready = false
    @Published private(set) var history: [BallObservation] = []
    @Published private(set) var points: [ForecastPoint] = []
    @Published var showInspector = true
    @Published var lead = 3.0
    @Published var showObservations = true
    @Published var marking = false
    @Published var error: String?
    @Published private(set) var method = BallMethod.history
    @Published private(set) var availableMethods = [BallMethod.history]
    @Published private(set) var comparingModels = false
    @Published private(set) var alternatives: [BallMethod: [ForecastPoint]] = [:]
    private var engine: ModelComparisonEngine?
    private var forecastWork: Task<Void, Never>?
    private var forecastGeneration = 0
    private var pendingForecast: ForecastRequest?
    private(set) var issuedCutoff: Double?
    private var issuedAnchor: ForecastPoint?
    @Published private(set) var playerTrails = PlayerTrails(near: [], far: [])
    @Published private(set) var showPlayers = true
    private(set) var lastBallPath: [ForecastPoint] = []
    private(set) var ballRevisionTime = ContinuousClock.now
    private(set) var playerRevisionTime = ContinuousClock.now
    private(set) var lastAlternatives: [BallMethod: [ForecastPoint]] = [:]
    private(set) var lastPlayerPaths = PlayerTrails(near: [], far: [])
    private var previousCutoff = -1.0
    @Published private(set) var pausedFrame: CGImage?
    var modelName: String { method.rawValue }
    private var stillTask: Task<Void, Never>?
    private var motionRows: [PlayerPair] = []
    /// Player feet known so far (loaded or detected), for the Body Forecast window.
    var playerRows: [PlayerPair] { motionRows }
    private var models: [BallMethod: BallForecaster] = [:]
    @Published private(set) var frozen: HeldForecast? {
        didSet { scoringReview = nil }
    }
    private var scoringReview: ScoringReview?
    @Published private(set) var rate: Float = 1
    private var timeline: [BallObservation] = []
    @Published var trackingEnabled = true
    @Published private(set) var scanning = false
    @Published private(set) var scanIssue: String?
    private let chunkLength = 5.0
    private var scanTask: Task<Void, Never>?
    private var currentChunk: Int?
    private var ballChunks = Set<Int>()
    private var playerChunks = Set<Int>()
    private var estimates: [BallObservation] = []
    private var cutTimes: [Double] = []
    private var timeToken: Any?
    private var statusToken: NSKeyValueObservation?
    private var endToken: NSObjectProtocol?
    private var scopes = Set<URL>()
    private let rememberWorkspace: Bool
    private var saved = LibraryState()
    private var bookmarks: [URL: Data] = [:]
    private var epoch = UUID()
    private var seekNumber = 0
    private var frameStepper: FrameStepper?
    private var frameWork: Task<Void, Never>?
    private var frameCursor: CMTime?
    private var seekDestination: CMTime?
    private var pendingFrames = 0
    private var frameGeneration = 0
    private var changedMarks: [URL: [BallObservation]] = [:]

    init(resources: URL? = Bundle.main.resourceURL, rememberWorkspace: Bool = false) {
        self.rememberWorkspace = rememberWorkspace
        var builtIns: [Clip] = []
        var issue: String?
        if let resources {
            for (folder, origin) in [("LocalStudy", "Match library"), ("MatchSample", "Match library")] {
                let dir = resources.appendingPathComponent(folder)
                guard FileManager.default.fileExists(atPath: dir.path) else { continue }
                do { builtIns += try Clip.library(in: dir, origin: origin) }
                catch { issue = error.localizedDescription }
            }
            for kind in BallMethod.allCases {
                guard let stem = kind.resource else { continue }
                let urls = [resources.appendingPathComponent("LocalStudy"), resources].map {
                    $0.appendingPathComponent(stem + ".mlmodelc")
                }
                guard let url = urls.first(where: { FileManager.default.fileExists(atPath: $0.path) }) else { continue }
                do { models[kind] = try BallForecaster(modelURL: url) }
                catch { issue = "Couldn’t load " + kind.rawValue + ". " + error.localizedDescription }
            }
        }
        if let resources {
            for dir in [resources.appendingPathComponent("LocalStudy"), resources] {
                let url = dir.appendingPathComponent("HalfSecondForecast.mlmodelc")
                if FileManager.default.fileExists(atPath: url.path) {
                    do { specialist = try HalfSecondForecaster(modelURL: url) }
                    catch { issue = "Couldn’t load the half-second specialist. " + error.localizedDescription }
                    break
                }
            }
        }
        clips = builtIns
        availableMethods = BallMethod.allCases.filter { models[$0] != nil }
        if availableMethods.isEmpty { availableMethods = [.history] }
        method = availableMethods.first ?? .history
        if rememberWorkspace {
            do { try restoreLibrary() } catch { issue = "Couldn’t restore your library. " + error.localizedDescription }
        }
        configureEngine()
        error = issue
        player.automaticallyWaitsToMinimizeStalling = false
        player.actionAtItemEnd = .pause
        timeToken = player.addPeriodicTimeObserver(forInterval: CMTime(value: 1, timescale: 12), queue: .main) { [weak self] _ in
            Task { @MainActor in
                guard let self, self.ready, !self.isSeeking else { return }
                self.update(at: self.player.currentTime().seconds)
                self.isPlaying = self.player.rate != 0
            }
        }
        if let first = clips.first { select(first) }
    }

    deinit {
        if let timeToken { player.removeTimeObserver(timeToken) }
        if let endToken { NotificationCenter.default.removeObserver(endToken) }
        for url in scopes { url.stopAccessingSecurityScopedResource() }
    }

    func select(_ next: Clip) {
        pause()
        cancelFrameSteps()
        frameStepper = FrameStepper(url: next.url)
        clearForecast()
        audioClockUnavailable = false
        epoch = UUID()
        let loadID = epoch
        seekNumber += 1
        seekDestination = nil
        scanTask?.cancel()
        currentChunk = nil
        ballChunks = []
        playerChunks = []
        estimates = []
        motionRows = next.playerTrack?.observations ?? []
        cutTimes = Array(Set((next.track?.cuts ?? []) + (next.playerTrack?.cuts ?? []))).sorted()
        playerTrails = PlayerTrails(near: [], far: [])
        stillTask?.cancel()
        pausedFrame = nil
        scanning = false
        scanIssue = nil
        clip = next
        ready = false
        marking = false
        isSeeking = false
        frozen = nil
        history = []
        points = []
        time = 0
        duration = 0
        rebuildTimeline()
        if let endToken { NotificationCenter.default.removeObserver(endToken) }
        endToken = nil
        statusToken = nil
        player.replaceCurrentItem(with: nil)
        Task { [self] in
            do {
                let asset = AVURLAsset(url: next.url)
                let d = try await asset.load(.duration).seconds
                guard d.isFinite, d > 0, let video = try await asset.loadTracks(withMediaType: .video).first
                else { throw StudioError("This movie has no playable video track.") }
                let natural = try await video.load(.naturalSize)
                let transform = try await video.load(.preferredTransform)
                let displayed = CGRect(origin: .zero, size: natural).applying(transform).standardized.size
                guard displayed.width > 0, displayed.height > 0 else { throw StudioError("Cannot read the movie dimensions.") }
                if let track = next.track, abs(d - track.duration) > 0.25 ||
                    abs(displayed.width - Double(track.width)) > 1 || abs(displayed.height - Double(track.height)) > 1 {
                    throw StudioError("This observation file belongs to a movie with different dimensions or duration.")
                }
                guard epoch == loadID else { return }
                size = displayed
                duration = d
                install(AVPlayerItem(asset: asset))
                ready = true
                seek(next.track?.startTime ?? 0)
            } catch {
                guard epoch == loadID else { return }
                self.error = error.localizedDescription
            }
        }
    }

    private func install(_ item: AVPlayerItem) {
        if let endToken { NotificationCenter.default.removeObserver(endToken) }
        mutedAudioTracks = []
        player.isMuted = muted
        player.sourceClock = muted || audioClockUnavailable ? CMClockGetHostTimeClock() : nil
        let loadID = epoch
        statusToken = item.observe(\.status, options: [.new, .initial]) { [weak self] item, _ in
            if item.status == .readyToPlay {
                Task { @MainActor in
                    guard let self, self.epoch == loadID, self.player.currentItem === item else { return }
                    self.configureSound()
                }
                return
            }
            guard item.status == .failed else { return }
            let message = item.error?.localizedDescription ?? "This movie could not be decoded."
            Task { @MainActor in
                guard let self, self.epoch == loadID, self.player.currentItem === item else { return }
                self.ready = false
                self.error = message
            }
        }
        endToken = NotificationCenter.default.addObserver(forName: AVPlayerItem.didPlayToEndTimeNotification,
                                                          object: item, queue: .main) { [weak self, weak item] _ in
            Task { @MainActor in
                guard let self, self.epoch == loadID, self.player.currentItem === item else { return }
                self.isPlaying = false
                self.update(at: self.duration)
            }
        }
        player.replaceCurrentItem(with: item)
    }

    private func configureSound() {
        player.isMuted = muted
        guard let item = player.currentItem else { return }
        if muted || audioClockUnavailable {
            player.sourceClock = CMClockGetHostTimeClock()
            // Muting the output alone still makes the audio device drive the clock.
            // Disable only the soundtrack(s) selected by the file or the user's locale.
            for track in item.tracks where track.isEnabled && track.assetTrack?.mediaType == .audio {
                if !mutedAudioTracks.contains(where: { $0 === track }) { mutedAudioTracks.append(track) }
                track.isEnabled = false
            }
        } else {
            player.sourceClock = nil
            for track in mutedAudioTracks { track.isEnabled = true }
            mutedAudioTracks = []
        }
    }

    func pause() {
        audioClockCheck?.cancel()
        player.pause()
        isPlaying = false
    }

    private func startPlayback() {
        scoringReview = nil
        audioClockCheck?.cancel()
        configureSound()
        let begin = player.currentTime().seconds
        player.playImmediately(atRate: rate)
        isPlaying = true
        guard !muted, !audioClockUnavailable, let item = player.currentItem, begin.isFinite else { return }
        audioClockCheck = Task { [weak self, weak item] in
            try? await Task.sleep(for: .seconds(1.25))
            guard !Task.isCancelled, let self, let item, self.player.currentItem === item,
                  self.isPlaying, !self.isSeeking, self.player.timeControlStatus == .playing,
                  let timebase = item.timebase, CMTimebaseGetEffectiveRate(timebase) == 0,
                  abs(item.currentTime().seconds - begin) < 0.025,
                  item.loadedTimeRanges.contains(where: { range in
                      let t = range.timeRangeValue
                      return t.start.seconds <= begin && t.end.seconds > begin + 0.25
                  })
            else { return }
            // On an unavailable audio clock AVPlayer can report "playing" while video
            // never advances. Let the video-only item timebase drive actual decoding.
            guard let movie = self.clip?.url,
                  item.tracks.contains(where: { $0.isEnabled && $0.assetTrack?.mediaType == .audio })
            else { return }
            do {
                let original = AVURLAsset(url: movie)
                guard let source = try await original.loadTracks(withMediaType: .video).first else { return }
                let range = try await source.load(.timeRange)
                let transform = try await source.load(.preferredTransform)
                let composition = AVMutableComposition()
                guard let video = composition.addMutableTrack(withMediaType: .video,
                                                              preferredTrackID: kCMPersistentTrackID_Invalid) else { return }
                try video.insertTimeRange(range, of: source, at: range.start)
                video.preferredTransform = transform
                guard !Task.isCancelled, self.player.currentItem === item, self.isPlaying else { return }
                self.audioClockUnavailable = true
                self.player.pause()
                self.install(AVPlayerItem(asset: composition))
                self.seek(begin, playAfter: true)
            } catch {
                guard !Task.isCancelled else { return }
                self.pause()
                self.error = error.localizedDescription
            }
        }
    }

    func retryAudio() {
        guard audioClockUnavailable, let url = clip?.url else { return }
        let wasPlaying = isPlaying
        let position = player.currentTime().seconds
        pause()
        audioClockUnavailable = false
        muted = false
        install(AVPlayerItem(url: url))
        seek(position, playAfter: wasPlaying)
    }

    func togglePlayback() {
        guard ready else { return }
        cancelFrameSteps()
        if isPlaying { pause(); update(at: player.currentTime().seconds); refreshStill(); return }
        marking = false
        stillTask?.cancel()
        pausedFrame = nil
        if time >= duration - 0.04 { seek(0, playAfter: true) }
        else { startPlayback() }
    }

    func setRate(_ speed: Float) {
        rate = speed
        if isPlaying { player.rate = speed }
    }

    func seek(_ requested: Double, playAfter: Bool = false) {
        cancelFrameSteps()
        guard requested.isFinite else { return }
        let target = min(duration, max(0, requested))
        seekExact(CMTime(seconds: target, preferredTimescale: 60000), playAfter: playAfter)
    }

    private func seekExact(_ target: CMTime, playAfter: Bool = false, review: ScoringReview? = nil) {
        guard ready else { return }
        pause()
        clearForecast()
        stillTask?.cancel()
        pausedFrame = nil
        seekNumber += 1
        let token = seekNumber
        seekDestination = target
        isSeeking = true
        scoringReview = review
        if let frozen, target.seconds < frozen.at { self.frozen = nil }
        // A review may seek to a future mark. Keep even the requested time private until arrival.
        if review == nil { update(at: target.seconds) }
        player.seek(to: target, toleranceBefore: .zero, toleranceAfter: .zero) { [weak self] finished in
            Task { @MainActor in
                guard let self, self.seekNumber == token else { return }
                self.isSeeking = false
                self.seekDestination = nil
                guard finished else {
                    self.scoringReview = nil
                    self.update(at: self.player.currentTime().seconds)
                    return
                }
                self.update(at: self.player.currentTime().seconds)
                if playAfter { self.startPlayback() }
                else { self.refreshStill() }
            }
        }
    }

    func refreshStill() {
        stillTask?.cancel()
        guard let url = clip?.url, !isPlaying, !isSeeking else { pausedFrame = nil; return }
        let generator = AVAssetImageGenerator(asset: AVURLAsset(url: url))
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: 1920, height: 1920)
        generator.requestedTimeToleranceBefore = .zero
        generator.requestedTimeToleranceAfter = .zero
        // Decode the marked source frame even if the playback clock quantizes its presentation time.
        let requested = scoringReview?.destination ?? player.currentTime()
        let request = seekNumber
        stillTask = Task { [weak self] in
            // Prefer the exact frame over an earlier keyframe. At movie end the player
            // can retain its last decoded surface even when the generator has no frame.
            try? await Task.sleep(for: .milliseconds(45))
            guard !Task.isCancelled, let image = try? await generator.image(at: requested), !Task.isCancelled,
                  let self, self.seekNumber == request, !self.isPlaying else { return }
            self.pausedFrame = image.image
        }
    }

    func selectMethod(_ kind: BallMethod) {
        guard availableMethods.contains(kind) else { return }
        clearForecast()
        method = kind
        frozen = nil
        update(at: time)
    }

    func step(_ seconds: Double) { seek(time + seconds) }

    private func cancelFrameSteps() {
        frameGeneration &+= 1
        frameWork?.cancel()
        frameWork = nil
        frameCursor = nil
        pendingFrames = 0
    }

    func stepFrame(_ direction: Int) {
        guard ready, let frameStepper, direction == 1 || direction == -1 else { return }
        scoringReview = nil
        pause()
        pendingFrames += direction
        guard frameWork == nil else { return }
        let generation = frameGeneration
        let start = frameCursor ?? seekDestination ?? player.currentTime()
        frameWork = Task { [weak self] in
            guard let self else { return }
            defer { if generation == frameGeneration { frameWork = nil } }
            var cursor = start
            do {
                while pendingFrames != 0 {
                    let step = pendingFrames > 0 ? 1 : -1
                    pendingFrames -= step
                    let target = try await frameStepper.target(from: cursor, direction: step > 0 ? .next : .previous)
                    guard !Task.isCancelled, generation == frameGeneration else { return }
                    cursor = target
                    frameCursor = target
                    seekExact(target)
                }
            } catch {
                guard !Task.isCancelled, generation == frameGeneration else { return }
                pendingFrames = 0
                self.error = error.localizedDescription
            }
        }
    }

    func setComparison(_ enabled: Bool) {
        clearForecast()
        frozen = nil
        comparingModels = enabled && models.count > 1
        update(at: time)
    }

    private func configureEngine() {
        engine = ModelComparisonEngine(models: models, specialist: hasBundledTransformer ? specialist : nil)
    }

    private func clearForecast() {
        forecastGeneration &+= 1
        pendingForecast = nil
        issuedCutoff = nil
        issuedAnchor = nil
        points = []
        alternatives = [:]
        lastAlternatives = [:]
    }

    // A slow worker may finish its current cutoff. Only the newest waiting cutoff is kept.
    private func schedule(_ request: ForecastRequest) {
        pendingForecast = request
        guard forecastWork == nil, engine != nil else { return }
        forecastWork = Task { [weak self] in
            guard let self else { return }
            defer { self.forecastWork = nil }
            while let next = self.pendingForecast, let engine = self.engine {
                self.pendingForecast = nil
                do {
                    let paths = try await engine.compare(at: next.cutoff, observations: next.observations,
                                                         sceneStart: next.sceneStart, methods: next.methods)
                    guard next.generation == self.forecastGeneration, !self.isSeeking, self.frozen == nil,
                          self.time == next.cutoff, self.history == next.observations else { continue }
                    self.publish(paths[self.method] ?? [], at: next.cutoff)
                    self.alternatives = self.comparingModels ? paths : [:]
                } catch {
                    guard next.generation == self.forecastGeneration, self.time == next.cutoff else { continue }
                    self.clearForecast()
                    self.pause()
                    self.error = error.localizedDescription
                }
            }
        }
    }

    private func publish(_ result: [ForecastPoint], at cutoff: Double) {
        ballRevisionTime = .now
        issuedCutoff = result.isEmpty ? nil : cutoff
        if let mark = history.last, mark.isVisible, cutoff - mark.time <= 0.4, let x = mark.x, let y = mark.y {
            issuedAnchor = ForecastPoint(horizon: 0, x: x, y: y)
        } else { issuedAnchor = nil }
        points = result
    }

    func update(at value: Double) {
        guard value.isFinite else { return }
        let dt = value - previousCutoff
        if !isSeeking, isPlaying, frozen == nil, dt > 0.001, dt < 0.25 {
            lastBallPath = ballTrail
            lastAlternatives = Dictionary(uniqueKeysWithValues: alternatives.keys.map { ($0, path(for: $0)) })
            lastPlayerPaths = drawnPlayers
        } else {
            lastBallPath = []
            lastAlternatives = [:]
            lastPlayerPaths = PlayerTrails(near: [], far: [])
        }
        previousCutoff = value
        time = max(0, min(value, duration))
        let sceneStart = cutTimes.last(where: { $0 <= time }) ?? 0
        if !isSeeking { prepareTracking(at: time) }
        playerRevisionTime = .now
        playerTrails = isSeeking ? PlayerTrails(near: [], far: []) :
            PlayerMotion.forecast(at: time, observations: motionRows, sceneStart: sceneStart)
        if sceneStart > value - dt { lastBallPath = []; lastAlternatives = [:]; lastPlayerPaths = PlayerTrails(near: [], far: []) }
        history = timeline.recent(at: time, since: sceneStart)
        if let frozen, frozen.at < sceneStart || frozen.at > time { self.frozen = nil }
        guard !isSeeking, history.filter({ $0.x != nil }).count >= 2 else { clearForecast(); return }
        if let issuedCutoff, issuedCutoff < sceneStart || issuedCutoff > time { clearForecast() }
        if frozen != nil { return }
        if models[method] != nil, comparingModels || isPlaying {
            schedule(ForecastRequest(cutoff: time, sceneStart: sceneStart, observations: history,
                                     methods: comparingModels ? Set(models.keys) : [method],
                                     generation: forecastGeneration))
            return
        }
        if let model = models[method] {
            do {
                var result = try model.predict(at: time, observations: history, sceneStart: sceneStart)
                if usesSpecialist, let i = result.firstIndex(where: { $0.horizon == 0.5 }),
                   let half = try specialist?.predict(at: time, observations: history, sceneStart: sceneStart) {
                    result[i] = half
                }
                publish(result, at: time)
            }
            catch {
                points = []
                pause()
                if self.error == nil { self.error = error.localizedDescription }
            }
        } else {
            publish(BallHistory.forecast(at: time, observations: timeline, sceneStart: sceneStart), at: time)
        }
    }

    var point: ForecastPoint? { frozen?.point ?? points.first { $0.horizon == lead } }
    var targetTime: Double? { point.map { (frozen?.at ?? issuedCutoff ?? time) + $0.horizon } }

    // Keep the original issuing frame on hold. Reveal later marks only as playback reaches them.
    var heightPlotMarks: ArraySlice<BallObservation> {
        guard ready, !isSeeking else { return [] }
        if scoringReview != nil && completedReview == nil { return [] }
        let cutoff = frozen?.at ?? issuedCutoff ?? time
        let start = max(cutTimes.last(where: { $0 <= cutoff }) ?? 0, cutoff - 1)
        let observedThrough = displayedScoringMark?.time ?? time
        let end = frozen == nil ? cutoff : min(observedThrough, max(cutoff + lead, scoringMark?.time ?? cutoff))
        return marks(from: start, through: end)
    }

    private func marks(from start: Double, through end: Double) -> ArraySlice<BallObservation> {
        var low = 0, high = timeline.count
        while low < high {
            let mid = low + (high - low) / 2
            if timeline[mid].time < start { low = mid + 1 } else { high = mid }
        }
        return timeline[low...].prefix { $0.time <= end }
    }

    var ballTrail: [ForecastPoint] {
        if let frozen { return frozen.ball }
        guard !points.isEmpty else { return [] }
        return [issuedAnchor].compactMap { $0 } + points.filter { $0.horizon <= lead }
    }

    func path(for kind: BallMethod) -> [ForecastPoint] {
        if let frozen { return frozen.alternatives[kind] ?? [] }
        guard let result = alternatives[kind], !result.isEmpty else { return [] }
        return [issuedAnchor].compactMap { $0 } + result.filter { $0.horizon <= lead }
    }

    var drawnPlayers: PlayerTrails {
        if let frozen { return frozen.players }
        return anchoredPlayers(playerTrails, at: time)
    }

    private func anchoredPlayers(_ trails: PlayerTrails, at cutoff: Double) -> PlayerTrails {
        var low = 0, high = motionRows.count
        while low < high {
            let mid = low + (high - low) / 2
            if motionRows[mid].t <= cutoff { low = mid + 1 } else { high = mid }
        }
        let earliest = max(cutTimes.last(where: { $0 <= cutoff }) ?? 0, cutoff - 0.4)
        func anchored(_ path: [PlayerPrediction], key: KeyPath<PlayerPair, PlayerPoint?>) -> [PlayerPrediction] {
            guard !path.isEmpty, low > 0 else { return path }
            let latest = motionRows[low - 1]
            guard latest.t >= earliest, let start = latest[keyPath: key] else { return path }
            return [PlayerPrediction(horizon: 0, x: start.x, y: start.y)] + path
        }
        return PlayerTrails(near: anchored(trails.near, key: \.near), far: anchored(trails.far, key: \.far))
    }

    func hold() {
        if frozen != nil { frozen = nil; update(at: time); return }
        guard let point, let cutoff = issuedCutoff else { return }
        let sceneStart = cutTimes.last { $0 <= cutoff } ?? 0
        let people = cutoff == time ? drawnPlayers :
            anchoredPlayers(PlayerMotion.forecast(at: cutoff, observations: motionRows, sceneStart: sceneStart), at: cutoff)
        let paths = Dictionary(uniqueKeysWithValues: alternatives.keys.map { ($0, path(for: $0)) })
        frozen = HeldForecast(at: cutoff, point: point, ball: ballTrail, players: people, alternatives: paths)
    }

    func mark(x: Double, y: Double) {
        guard marking, ready, !isSeeking, !isPlaying, let clip,
              (0...1).contains(x), (0...1).contains(y) else { return }
        let mark = BallObservation(time: player.currentTime().seconds, x: x, y: y)
        var manual = changedMarks[clip.id] ?? []
        manual.removeAll { abs($0.time - mark.time) < 0.001 }
        manual.append(mark)
        changedMarks[clip.id] = manual
        rebuildTimeline()
        update(at: time)
    }

    private func rebuildTimeline() {
        guard let clip else { return }
        let raw = (clip.track?.observations ?? []) + (trackingEnabled ? estimates : [])
        var byTime = Dictionary(raw.map { ($0.time, $0) }, uniquingKeysWith: { _, last in last })
        for mark in changedMarks[clip.id] ?? [] { byTime[mark.time] = mark }
        timeline = byTime.values.sorted { $0.time < $1.time }
    }

    func setTracking(_ enabled: Bool) {
        trackingEnabled = enabled
        rebuildTimeline()
        refreshTracking()
    }

    func setPlayers(_ enabled: Bool) {
        showPlayers = enabled
        refreshTracking()
    }

    private func refreshTracking() {
        scanIssue = nil
        scanTask?.cancel()
        currentChunk = nil
        scanning = false
        update(at: time)
    }

    // Analyze small segments around the playhead. Seeking reprioritizes the decoder.
    // Each accepted mark uses only pixels at or before its timestamp.
    private func prepareTracking(at position: Double) {
        guard ready, let clip, scanIssue == nil, position < duration else { return }
        let detectBall = trackingEnabled && clip.track == nil
        let detectPlayers = showPlayers && clip.playerTrack == nil
        let chunk = Int(position / chunkLength)
        guard let next = [chunk, chunk + 1].first(where: {
            (detectBall && !ballChunks.contains($0)) || (detectPlayers && !playerChunks.contains($0))
        }), next != currentChunk else { return }
        let start = Double(next) * chunkLength
        guard start < duration else { return }
        let needsBall = detectBall && !ballChunks.contains(next)
        let needsPlayers = detectPlayers && !playerChunks.contains(next)
        scanTask?.cancel()
        currentChunk = next
        scanning = true
        let warmup = max(0, start - 1)
        let end = min(duration, start + chunkLength)
        let clipID = epoch
        scanTask = Task { [weak self] in
            do {
                async let ball = needsBall ? VisionBallScanner.scan(movieURL: clip.url, from: warmup, duration: end - warmup) : BallScan()
                async let people: PlayerTrack? = needsPlayers ? PlayerMotionScanner.scan(movieURL: clip.url, from: warmup, duration: end - warmup) : nil
                let (scan, poses) = try await (ball, people)
                try Task.checkCancellation()
                guard let self, self.epoch == clipID else { return }
                self.estimates.append(contentsOf: scan.observations.filter { $0.time >= start && $0.time < end })
                if let poses {
                    self.motionRows.append(contentsOf: poses.observations.filter { $0.t >= start && $0.t < end })
                    self.motionRows.sort { $0.t < $1.t }
                }
                let cuts = scan.cuts + (poses?.cuts ?? [])
                self.cutTimes = Array(Set(self.cutTimes + cuts.filter { $0 >= start && $0 < end })).sorted()
                if needsBall { self.ballChunks.insert(next) }
                if needsPlayers { self.playerChunks.insert(next) }
                self.currentChunk = nil
                self.scanning = false
                self.rebuildTimeline()
                self.update(at: self.time)
            } catch {
                guard !Task.isCancelled, let self, self.epoch == clipID else { return }
                self.scanIssue = error.localizedDescription
                self.currentChunk = nil
                self.scanning = false
            }
        }
    }

    var observationsLabel: String {
        if let track = clip?.track {
            return track.observationSource ?? "Ball marks from file"
        }
        return trackingEnabled ? "Vision estimates and manual marks" : "Manual marks"
    }

    var canSave: Bool { ready && !timeline.isEmpty }

    func saveTrack() {
        guard let clip, ready, !timeline.isEmpty else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.json]
        panel.nameFieldStringValue = clip.url.deletingPathExtension().lastPathComponent + ".roger.json"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            var track = TrackFile(schema: 1, title: clip.title, source: clip.track?.source ?? "Imported movie",
                                  movieFile: clip.url.lastPathComponent, width: Int(size.width.rounded()),
                                  height: Int(size.height.rounded()), startTime: min(time, max(0, duration - 0.05)),
                                  duration: duration, observations: timeline, cuts: cutTimes, observationSource: observationsLabel)
            track.subtitle = clip.track?.subtitle
            track.sourceURL = clip.track?.sourceURL
            track.originalTitle = clip.track?.originalTitle
            track.license = clip.track?.license
            track.videoSHA256 = clip.track?.videoSHA256
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(track).write(to: url, options: .atomic)
        } catch { self.error = error.localizedDescription }
    }

    private func closestScoringMark(through latest: Double) -> BallObservation? {
        guard let held = frozen, let target = targetTime else { return nil }
        let nextCut = cutTimes.first(where: { $0 > held.at }) ?? .infinity
        guard target < nextCut else { return nil }
        let candidates = marks(from: target - Self.scoringTolerance,
                               through: min(latest, target + Self.scoringTolerance))
        return candidates.filter { $0.isVisible && $0.time > held.at && $0.time < nextCut }
            .min { abs($0.time - target) < abs($1.time - target) }
    }

    func reviewScoringFrame() {
        guard ready, !isSeeking, let target = targetTime, frozen != nil,
              target - Self.scoringTolerance <= duration else { return }
        let end = min(duration, target + Self.scoringTolerance)
        let mark = closestScoringMark(through: end)
        // Round upward by at most a nanosecond so a rational sample boundary stays on its frame.
        let landing = CMTime(value: Int64(ceil((mark?.time ?? end) * 1e9)), timescale: 1_000_000_000)
        cancelFrameSteps()
        seekExact(landing, review: ScoringReview(destination: landing, mark: mark))
    }

    private var completedReview: ScoringReview? {
        guard let review = scoringReview, ready, frozen != nil, !isSeeking, !isPlaying,
              abs(time - review.destination.seconds) < 0.001 else { return nil }
        // The paused image arrives asynchronously after AVPlayer completes its seek.
        if review.mark != nil && pausedFrame == nil { return nil }
        return review
    }

    var displayedScoringMark: BallObservation? { completedReview?.mark }
    var reviewedWithoutMark: Bool { completedReview.map { $0.mark == nil } ?? false }

    var scoringMark: BallObservation? {
        guard ready, !isSeeking, frozen != nil else { return nil }
        if scoringReview != nil { return displayedScoringMark }
        guard let target = targetTime, time >= target else { return nil }
        return closestScoringMark(through: time)
    }

    func miss(of endpoint: ForecastPoint) -> Double? {
        guard let mark = scoringMark, let x = mark.x, let y = mark.y else { return nil }
        return hypot((endpoint.x-x)*size.width, (endpoint.y-y)*size.height)
    }

    var comparison: String? {
        guard let held = frozen, let mark = scoringMark, let pixels = miss(of: held.point) else { return nil }
        return String(format: "%.0f px from the mark at %.3f s", pixels, mark.time)
    }

    private func access(_ url: URL) {
        if !scopes.contains(url), url.startAccessingSecurityScopedResource() { scopes.insert(url) }
    }

    private func restoreLibrary() throws {
        saved = try LibraryState.load()
        for entry in saved.entries {
            guard let url = try? LibraryState.resolve(entry.bookmark) else { continue }
            access(url)
            guard FileManager.default.fileExists(atPath: url.path) else { continue }
            let item = Clip(url: url, track: entry.track, origin: "Imported", playerTrack: entry.players)
            clips.append(item)
            bookmarks[item.id] = entry.bookmark
        }
        for (name, bookmark) in saved.models {
            guard let kind = BallMethod(rawValue: name), let url = try? LibraryState.resolve(bookmark) else { continue }
            access(url)
            if let loaded = try? BallForecaster(modelURL: url) {
                models[kind] = loaded
                if kind == .transformer { hasBundledTransformer = false }
            }
        }
        availableMethods = BallMethod.allCases.filter { models[$0] != nil }
        if availableMethods.isEmpty { availableMethods = [.history] }
        method = availableMethods.first ?? .history
    }

    private func saveLibrary() throws {
        saved.entries = clips.compactMap { clip in
            guard let data = bookmarks[clip.id] else { return nil }
            return LibraryState.Entry(bookmark: data, track: clip.track, players: clip.playerTrack)
        }
        try saved.save()
    }

    func forget(_ item: Clip) {
        guard item.origin == "Imported" else { return }
        clips.removeAll { $0.id == item.id }
        bookmarks.removeValue(forKey: item.id)
        changedMarks.removeValue(forKey: item.id)
        if item.id == clip?.id {
            if let first = clips.first { select(first) }
            else {
                pause()
                epoch = UUID()
                seekNumber += 1
                scanTask?.cancel()
                stillTask?.cancel()
                player.replaceCurrentItem(with: nil)
                ready = false
                cancelFrameSteps()
                frameStepper = nil
                clip = nil
                duration = 0
                time = 0
                history = []
                clearForecast()
                frozen = nil
                timeline = []
                playerTrails = PlayerTrails(near: [], far: [])
            }
        }
        if rememberWorkspace { do { try saveLibrary() } catch { self.error = error.localizedDescription } }
    }

    func importModel() {
        let panel = NSOpenPanel()
        panel.title = "Open a RogerNet forecast model"
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.treatsFilePackagesAsDirectories = false
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            guard ["mlpackage", "mlmodelc", "mlmodel"].contains(url.pathExtension.lowercased())
            else { throw StudioError("Choose a RogerNet .mlpackage, .mlmodel or .mlmodelc.") }
            access(url)
            let loaded = try BallForecaster(modelURL: url)
            guard let kind = BallMethod.allCases.first(where: { $0.rawValue.lowercased() == loaded.architecture.lowercased() }),
                  kind != .history else { throw StudioError("Choose a RogerNet GRU, PINN or Transformer package with architecture metadata.") }
            models[kind] = loaded
            if kind == .transformer { hasBundledTransformer = false }
            configureEngine()
            availableMethods = BallMethod.allCases.filter { models[$0] != nil }
            selectMethod(kind)
            if rememberWorkspace {
                saved.models[kind.rawValue] = try LibraryState.bookmark(url)
                try saveLibrary()
            }
        } catch { self.error = error.localizedDescription }
    }

    func importFiles(folder: Bool = false) {
        let panel = NSOpenPanel()
        panel.title = folder ? "Open a match library" : "Open movies and optional observation files"
        panel.canChooseDirectories = folder
        panel.canChooseFiles = !folder
        panel.allowsMultipleSelection = !folder
        if !folder { panel.allowedContentTypes = [.movie, .json] }
        guard panel.runModal() == .OK else { return }
        open(urls: panel.urls, folder: folder)
    }

    func open(urls: [URL], folder: Bool = false) {
        guard !urls.isEmpty else { return }
        for url in urls { access(url) }
        do {
            var added: [Clip]
            if folder {
                added = try Clip.library(in: urls[0], origin: "Imported")
            } else {
                let movies = urls.filter { $0.pathExtension.lowercased() != "json" }
                added = movies.map { url in
                    clips.first { $0.id == url.standardizedFileURL } ?? Clip(url: url, track: nil, origin: "Imported")
                }
                let files = urls.filter { $0.pathExtension.lowercased() == "json" }
                let players = files.filter { $0.lastPathComponent.hasSuffix(".players.json") }
                for url in files where !players.contains(url) {
                    let track = try TrackFile.read(url)
                    let movie = url.deletingLastPathComponent().appendingPathComponent(track.movieFile).standardizedFileURL
                    guard let old = (added + clips).first(where: { $0.id == movie }) else {
                        throw StudioError("Select the movie with its observation files, or open their folder.")
                    }
                    let updated = Clip(url: old.url, track: track, origin: "Imported", playerTrack: old.playerTrack)
                    if let i = added.firstIndex(where: { $0.id == movie }) { added[i] = updated }
                    else { added.append(updated) }
                }
                for url in players {
                    let stem = url.deletingPathExtension().deletingPathExtension().standardizedFileURL
                    guard var item = (added + clips).first(where: { $0.id.deletingPathExtension() == stem }) else {
                        throw StudioError("Select the movie with its player track, or open their folder.")
                    }
                    item.playerTrack = try Clip.readPlayers(url, matching: item.track)
                    if let i = added.firstIndex(where: { $0.id == item.id }) { added[i] = item }
                    else { added.append(item) }
                }
            }
            guard let first = added.first else { throw StudioError("This folder contains no .roger.json match tracks. Use Open Movie to import an unmarked movie.") }
            for item in added {
                clips.removeAll { $0.id == item.id }
                if item.track != nil { changedMarks.removeValue(forKey: item.id) }
                clips.append(item)
            }
            select(first)
            if rememberWorkspace {
                for item in added { bookmarks[item.id] = try LibraryState.bookmark(item.url) }
                try saveLibrary()
            }
        } catch { self.error = error.localizedDescription }
    }
}
