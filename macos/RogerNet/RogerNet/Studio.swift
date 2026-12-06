// Coordinate movie playback, scoped file access, past-only inputs, and on-device forecasts.
import AppKit
import AVFoundation
import SwiftUI
import UniformTypeIdentifiers

// A user identifies the first ground contact on a decoded frame. It stays local to this hold.
struct BounceMeasurement {
    let stamp: Double
    let ground: CGPoint
    let predicted: CGPoint
    let pixels: Double
    let timing: Double // Signed seconds. Positive means the forecast landed late.
    var summary: String {
        let ms = Int((abs(timing) * 1000).rounded())
        let when = ms == 0 ? "same time" : "\(ms) ms " + (timing > 0 ? "late" : "early")
        return String(format: "%.0f px from your mark · %@", pixels, when)
    }
}

// A paused-frame comparison can only use a measurement on the decoded image being shown.
struct HeldBallFrame {
    enum Source: String {
        case detector = "Tracked ball", reviewed = "Reviewed ball", manual = "Your ball mark"
    }
    let stamp: Double
    let elapsed: Double
    let predicted: CGPoint
    let measured: CGPoint
    let pixels: CGFloat
    let source: Source
    static func exactMark(_ rows: [BallObservation], at stamp: Double) -> BallObservation? {
        // Sidecars can round timestamps. Never pull a measurement from a later or adjacent frame.
        rows.observed(since: stamp - 0.0001, through: stamp).last
    }
    var summary: String { String(format: "%.0f px from %@", pixels, source.rawValue.lowercased()) }
}

struct HeldForecast {
    let matchingPose: PlayerPair?
    let observationSource: String
    let at: Double
    let point: ForecastPoint
    let ball: [ForecastPoint]
    let players: PlayerTrails
    let alternatives: [BallMethod: [ForecastPoint]]
    let flights: [BallMethod: CourtFlight]
}

struct HeldStrike: Identifiable, Equatable {
    enum Source: String { case detected = "Detected", marked = "Marked" }
    let time: Double
    let source: Source
    var id: Double { time }
    func title(since cutoff: Double) -> String {
        String(format: "%@ hit · +%.2f s", source.rawValue, time - cutoff)
    }
}

enum InspectorSubject: String, CaseIterable { case ball = "Ball", players = "Players" }
enum ForecastTiming: String, CaseIterable {
    case continuous = "Continuous", automatic = "After a detected hit", afterHit = "After a marked hit"
}
enum BallView: Hashable { case shot, rally }
enum PlayerFigureMode: String, CaseIterable { case observed = "Video", predicted = "Forecast" }

// Own the Core ML model on one worker, independently of the ball-model queues and the video clock.
private actor PoseWorker {
    let model: PlayerPoseTransformer
    nonisolated let footPlacement: PoseFootPlacement?
    init(_ url: URL) throws {
        let loaded = try PlayerPoseTransformer(modelURL: url)
        model = loaded
        footPlacement = loaded.placement
    }
    func run(_ rows: [PlayerPair], at time: Double, since scene: Double) throws -> PlayerPoseForecasts {
        try model.forecast(at: time, observations: rows, sceneStart: scene)
    }
}

private struct IssuedPoses {
    let observation: PlayerPair
    let result: PlayerPoseForecasts

    func frame(lead: Double) -> PlayerPair? {
        let near = result.near.first { $0.horizon == lead }
        let far = result.far.first { $0.horizon == lead }
        guard near != nil || far != nil else { return nil }
        return PlayerPair(t: observation.t + lead, near: near?.anchor, far: far?.anchor, nearPose: near?.pose, farPose: far?.pose)
    }
}

private struct ForecastRequest {
    let cutoff: Double
    let sceneStart: Double
    let observations: [BallObservation]
    let methods: Set<BallMethod>
    let generation: Int
    let allowEarlyHalf: Bool
}

// Each decoder publishes its own completed chunk. A slow ball scan must never hold up feet.
private final class ScanLane {
    var task: Task<Void, Never>?
    var active: Int?
    var complete = Set<Int>()
    var issue: String?

    func cancel() {
        task?.cancel()
        task = nil
        active = nil
        issue = nil
    }
}

@MainActor
final class Studio: ObservableObject {
    static let scoringTolerance = 0.06
    private struct ScoringReview {
        let destination: CMTime
        let mark: BallObservation?
    }
    // Never expose a future scoring label while the player is seeking or decoding.
    private var scoringReview: ScoringReview?
    private(set) var ballRevisionTime = ContinuousClock.now
    private(set) var playerRevisionTime = ContinuousClock.now
    private(set) var previousBallPaths: [BallMethod: [ForecastPoint]] = [:]

    static let leads: [Double] = [0.2, 0.5, 1, 2, 3, 4, 5]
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
    private var ballAppearanceModel: BallAppearanceRanker?
    private var videoBallScanner: VideoBallHeatmapScanner?
    private var hasBundledTransformer = true
    var usesSpecialist: Bool { method == .transformer && hasBundledTransformer && specialist != nil }
    @Published var clips: [Clip] = []
    @Published private(set) var clip: Clip?
    @Published private(set) var time = 0.0
    @Published private(set) var duration = 0.0
    @Published private(set) var size = CGSize(width: 16, height: 9)
    private(set) var frameDuration = 1.0 / 30
    @Published private(set) var isPlaying = false
    @Published private(set) var isSeeking = false
    @Published private(set) var ready = false
    @Published private(set) var history: [BallObservation] = []
    private(set) var observedBallTrail: [BallObservation] = []
    @Published private(set) var points: [ForecastPoint] = []
    @Published var showInspector = true
    @Published var inspectorSubject = InspectorSubject.ball
    @Published private var reviewedLead = 3.0
    @Published private var rawLead = 3.0
    var lead: Double {
        get { usesRawBall ? rawLead : reviewedLead }
        set {
            if usesRawBall { rawLead = newValue }
            else { reviewedLead = newValue }
        }
    }
    @Published private(set) var forecastTiming: ForecastTiming = .continuous
    @Published private(set) var racketHits: [URL: [Double]] = [:]

    private var hintModel: RacketHitHints?
    private var hintWork: Task<Void, Never>?
    private struct HintRequest: Equatable { let clip: URL; let end, start, last: Double; let agreement: Bool }
    private var hintRequest: HintRequest?
    private var completedHintRequest: HintRequest?
    private struct ReviewStrikeRequest: Equatable {
        let clip: URL
        let cutoff, end: Double
        let revision: Int
    }
    private var ballRevision = 0
    private var reviewStrikeRequest: ReviewStrikeRequest?
    private var reviewStrikeWork: Task<Void, Never>?
    @Published private var reviewHints: [RacketHitHint] = []
    private var reviewHintsFor: ReviewStrikeRequest?

    private func clearReviewStrikes() {
        reviewStrikeWork?.cancel()
        reviewStrikeWork = nil
        reviewStrikeRequest = nil
        reviewHintsFor = nil
        if !reviewHints.isEmpty { reviewHints = [] }
    }

    private func updateReviewStrikes(at position: Double) {
        guard let held = frozen, showsTimedBallTrail, !isSeeking, offersHitHints,
              let model = hintModel, let clip else { return }
        let end = min(isPlaying ? floor(position * 8) / 8 : position, held.at + held.point.horizon)
        guard end > held.at else { return }
        let request = ReviewStrikeRequest(clip: clip.id, cutoff: held.at, end: end, revision: ballRevision)
        guard request != reviewStrikeRequest else { return }
        reviewStrikeRequest = request
        reviewStrikeWork?.cancel()
        // A vote just after the hold may depend on ball observations earlier in the same scan.
        let start = floor(held.at / chunkLength) * chunkLength
        let rows = estimates.observed(since: start, through: end)
        let seams = stride(from: start, through: end, by: chunkLength)
        let resets = (trackStarts + cutTimes).filter { $0 >= start && $0 <= end }
        let boundaries = Set(Array(seams) + resets).sorted()
        let work = Task.detached(priority: .utility) {
            var hits: [RacketHitHint] = []
            for (index, lower) in boundaries.enumerated() {
                if Task.isCancelled { break }
                let upper = index + 1 < boundaries.count ? boundaries[index + 1].nextDown : end
                hits += model.scan(rows, since: lower, through: upper, agreement: true)
                    .filter { $0.contact > request.cutoff && $0.availableAt <= end }
            }
            return hits
        }
        reviewStrikeWork = Task { [weak self] in
            let hits = await withTaskCancellationHandler(operation: { await work.value }, onCancel: { work.cancel() })
            guard !Task.isCancelled, let self, reviewStrikeRequest == request else { return }
            reviewHintsFor = request
            reviewHints = hits
        }
    }

    var heldStrikes: [HeldStrike] {
        guard let clip, let held = frozen, showsTimedBallTrail, !isSeeking,
              let displayed = isPlaying ? time : pausedFrameTime else { return [] }
        let end = min(time, displayed, held.at + held.point.horizon)
        let manual = (racketHits[clip.id] ?? []).filter { held.at < $0 && $0 <= end }
        var result = manual.map { HeldStrike(time: $0, source: .marked) }
        if offersHitHints, let key = reviewHintsFor, key.clip == clip.id,
           key.cutoff == held.at, key.revision == ballRevision {
            for hint in reviewHints where hint.availableAt <= end {
                if !manual.contains(where: { abs($0 - hint.contact) <= 0.12 }) {
                    result.append(HeldStrike(time: hint.contact, source: .detected))
                }
            }
        }
        return result.sorted { $0.time < $1.time }
    }

    func viewHeldStrike(_ strike: HeldStrike) {
        guard heldStrikes.contains(strike) else { return }
        seekToTargetFrame(strike.time)
    }
    #if ROGERNET_UI_BENCHMARK
    var heldStrikeAnalysisFinished: Bool {
        guard let held = frozen, let stamp = pausedFrameTime else { return false }
        let end = min(time, stamp, held.at + held.point.horizon)
        if end <= held.at { return true }
        return reviewStrikeRequest == reviewHintsFor && reviewHintsFor.map {
            $0.cutoff == held.at && $0.revision == ballRevision && abs($0.end-end) < 1e-7
        } == true
    }
    var timingAnalysisFinished: Bool {
        guard let request = hintRequest else { return false }
        return request == completedHintRequest && abs(request.end-time) < 0.00011
    }
    #endif
    @Published private var latestHitHint: RacketHitHint?
    @Published private var reviewingHintAt: Double?
    var canUseMotionHints: Bool { hintModel != nil && clip != nil }
    var offersHitHints: Bool { canUseMotionHints && usesRawBall && trackingEnabled }
    var availableForecastTimings: [ForecastTiming] {
        ForecastTiming.allCases.filter { $0 != .automatic || canUseMotionHints }
    }

    func enableMotionHints() {
        guard canUseMotionHints else { return }
        if !usesRawBall { setUseReviewedMarks(false) }
        setTracking(true)
    }

    var visibleHitHint: RacketHitHint? {
        guard forecastTiming == .afterHit, offersHitHints, !isSeeking, frozen == nil,
              let h = latestHitHint, let clip, let request = hintRequest,
              request.clip == clip.id, h.contact >= request.start,
              h.availableAt <= time, time - h.availableAt <= 2.5,
              !cutTimes.contains(where: { h.contact < $0 && $0 <= time }),
              !(racketHits[clip.id] ?? []).contains(where: { abs($0 - h.contact) <= 0.22 && $0 <= time })
        else { return nil }
        return h
    }

    func reviewHitHint() {
        guard let h = visibleHitHint else { return }
        pause()
        reviewingHintAt = h.contact
        seekToTargetFrame(h.contact)
    }

    private func updateHitHints(at t: Double) {
        guard ready, !isSeeking, forecastTiming != .continuous, offersHitHints, frozen == nil,
              let model = hintModel, let clip else {
            hintWork?.cancel(); hintWork = nil; hintRequest = nil; completedHintRequest = nil
            if latestHitHint != nil { latestHitHint = nil }
            return
        }
        // Quantizing the input clock during playback avoids redoing equivalent classifications.
        // A new scan of the same paused frame is still picked up through its last observation.
        let end = isPlaying ? floor(t * 8) / 8 : t
        let scene = cutTimes.last(where: { $0 <= end }) ?? 0
        let start = max(ballTrackStart(at: end, since: scene), floor(end/5)*5)
        let rows = estimates.observed(since: start, through: end)
        let agreement = forecastTiming == .automatic
        let key = HintRequest(clip: clip.id, end: end, start: start, last: rows.last?.time ?? -1, agreement: agreement)
        guard hintRequest != key else { return }
        hintRequest = key; hintWork?.cancel()
        let work = Task.detached(priority: .utility) { model.scan(rows, since: start, through: end, agreement: agreement).last }
        hintWork = Task { [weak self] in
            let h = await withTaskCancellationHandler(operation: { await work.value }, onCancel: { work.cancel() })
            guard !Task.isCancelled, let self, hintRequest == key else { return }
            completedHintRequest = key
            let changed = latestHitHint != h
            if changed { latestHitHint = h }
            if agreement && (changed || !isPlaying) {
                if changed { clearForecast(); lastPlayerPaths = PlayerTrails(near: [], far: []) }
                update(at: time)
            }
        }
    }

    // Marks describe this movie only. A future mark can never activate an earlier frame.
    func recentRacketHit(at t: Double) -> Double? {
        guard t.isFinite, let clip, let hit = racketHits[clip.id]?.last(where: { $0 <= t }),
              t - hit <= 3, !(cutTimes.contains { hit < $0 && $0 <= t }),
              !(playerCutTimes.contains { hit < $0 && $0 <= t }) else { return nil }
        return hit
    }

    // A contact estimate belongs to its own movie, track, and decision time. Seeking backwards
    // must never use the second vote before it could have been seen.
    func timedContact(at t: Double) -> Double? {
        if forecastTiming == .afterHit { return recentRacketHit(at: t) }
        guard forecastTiming == .automatic, offersHitHints, !isSeeking, let clip,
              let request = hintRequest, request.agreement, request.clip == clip.id,
              isPlaying || completedHintRequest == request,
              let h = latestHitHint, h.contact >= request.start, h.availableAt <= t,
              t-h.contact <= 3, floor(t/5)*5 <= h.contact,
              ballTrackStart(at: t, since: 0) <= h.contact,
              !cutTimes.contains(where: { h.contact < $0 && $0 <= t }),
              !playerCutTimes.contains(where: { h.contact < $0 && $0 <= t }) else { return nil }
        return h.contact
    }

    func allowsShotForecast(at t: Double) -> Bool {
        guard forecastTiming != .continuous else { return true }
        guard let hit = timedContact(at: t), t-hit >= 0.30-1e-7 else { return false }
        let start = usesRawBall ? max(hit.nextUp, ballTrackStart(at: t, since: hit.nextUp)) : hit.nextUp
        var first: Double?, prior: Double?, count = 0
        for m in timeline.observed(since: start, through: t) where m.isVisible {
            if let prior, m.time - prior > 0.24 { first = nil; count = 0 }
            first = first ?? m.time
            prior = m.time
            count += 1
        }
        guard count >= 3, let first, let prior else { return false }
        return prior - first >= 0.065 && t - prior <= 0.24
    }

    func setForecastTiming(_ timing: ForecastTiming) {
        guard timing != forecastTiming, availableForecastTimings.contains(timing) else { return }
        frozen = nil; checkingPose = nil; checkedVideoPose = nil
        lastPlayerPaths = PlayerTrails(near: [], far: [])
        reviewingHintAt = nil
        hintWork?.cancel(); hintWork = nil; hintRequest = nil; latestHitHint = nil
        forecastTiming = timing
        if timing == .automatic { enableMotionHints() }
        clearForecast()
        update(at: time)
    }

    var canMarkRacketHit: Bool {
        ready && !isPlaying && !isSeeking && !placingPoint && pausedFrameTime != nil
    }

    func markRacketHit() {
        guard canMarkRacketHit, let clip, let stamp = pausedFrameTime else { return }
        frozen = nil; checkingPose = nil; checkedVideoPose = nil
        var marks = racketHits[clip.id] ?? []
        marks.removeAll { abs($0-stamp) < 1e-5 }
        marks.append(stamp)
        racketHits[clip.id] = marks.sorted()
        reviewingHintAt = nil
        forecastTiming = .afterHit
        lastPlayerPaths = PlayerTrails(near: [], far: [])
        clearForecast(); update(at: time)
    }

    func removeRacketHit() {
        guard let clip, let latest = recentRacketHit(at: time), !isPlaying else { return }
        racketHits[clip.id]?.removeAll { $0 == latest }
        frozen = nil; checkingPose = nil; checkedVideoPose = nil
        clearForecast(); update(at: time)
    }

    var shotTimingExplanation: String {
        if forecastTiming == .automatic {
            guard offersHitHints else { return "Video tracking is off. Enable it to detect the next racket strike." }
            guard let hit = timedContact(at: time) else { return "Watching for a racket strike. Two consecutive motion estimates must agree. Some strikes may be missed." }
            let stamp = StudioClock.time(hit, precise: true)
            return allowsShotForecast(at: time)
                ? "Detected hit at " + stamp + ". Following the outgoing shot."
                : "Detected hit at " + stamp + ". Waiting for the outgoing ball."
        }
        if let proposed = reviewingHintAt, let stamp = pausedFrameTime, abs(stamp-proposed) <= frameDuration+1e-5, !isPlaying {
            return "Possible contact frame. Step through the strike and mark the frame where the racket meets the ball."
        }
        guard let hit = recentRacketHit(at: time) else {
            return "Pause on the frame where the racket meets the ball and mark it. A court bounce does not start a forecast."
        }
        if !allowsShotForecast(at: time) {
            return "Hit marked at " + StudioClock.time(hit, precise: true) + ". Play or step at least 0.30 s forward to see the outgoing ball."
        }
        return "Hit marked at " + StudioClock.time(hit, precise: true) + ". Forecasts update for up to three seconds after the hit."
    }

    @Published var showObservations = true
    @Published var showForecastEndpoint = true
    var ballView: BallView { showForecastEndpoint || comparingModels ? .rally : .shot }
    var showsTimedBallTrail: Bool { ballView == .rally }
    var canChangeBallView: Bool { frozen == nil && !isCheckingPose && !comparingModels }

    // Both views use the same issued observations. Switching never seeks or re-runs the model.
    func setBallView(_ view: BallView) {
        guard canChangeBallView else { return }
        showForecastEndpoint = view == .rally
    }

    var hasEarlyHalfPoint: Bool {
        if let frozen { return frozen.ball.count == 1 && frozen.ball.first?.horizon == 0.5 }
        return points.count == 1 && points.first?.horizon == 0.5
    }

    func showEarlyBallPosition() {
        guard hasEarlyHalfPoint, frozen == nil, canChangeBallView else { return }
        lead = 0.5
        setBallView(.rally)
    }

    var ballViewExplanation: String {
        if hasEarlyHalfPoint {
            return showsTimedBallTrail && lead == 0.5
                ? "The yellow square marks the ball forecast half a second ahead. Only the endpoint is available this early in the shot."
                : "A half-second ball position is available. Longer trails and bounce estimates need more of this camera shot."
        }
        if showsTimedBallTrail {
            if let point, let at = frozen?.at ?? issuedCutoff, let court = courtProjection(at: at),
               court.insideSinglesOutline(SIMD2(point.x, point.y)) == false {
                return "The +\(StudioClock.lead(point.horizon)) s target appears outside the singles outline. Ball height is unknown at that time."
            }
            return lead >= 1
                ? "Purple starts at the tracked ball. Yellow marks +\(StudioClock.lead(lead)) s. A return can change the path."
                : "Purple starts at the tracked ball. Yellow marks the predicted ball at +\(StudioClock.lead(lead)) s."
        }
        guard let flight = flight(for: method) else { return "Waiting for enough ball movement to estimate this shot." }
        guard let landing = flight.landing else {
            return courtAligned ? "Short flight estimate. A bounce could not be located from this frame." :
                "Short flight estimate. Align the court to estimate where the ball lands."
        }
        let at = frozen?.at ?? issuedCutoff ?? time
        guard let court = courtProjection(at: at), let p = court.court(SIMD2(landing.x, landing.y), height: 0) else {
            return "The oval marks the estimated first bounce."
        }
        let half = p.y >= 0 ? "near half" : "far half"
        let region: String
        if abs(p.y) > 11.885 { region = "beyond the baseline" }
        else if abs(p.x) > 4.115 { region = "wide of the singles sideline" }
        else { region = abs(p.y) > 6.4 ? "behind the service line" : "inside the service line" }
        return "Estimated bounce in \(String(format: "%.2f", max(0, flight.duration - flight.age))) s · \(half), \(region)."
    }
    @Published var showBallHeight = false
    @Published var showCourtGuide = false {
        didSet { if !showCourtGuide { discardCourtProposal() } }
    }
    @Published private(set) var courtFollowBusy = false
    @Published private(set) var courtFollowNote: String?
    @Published private(set) var proposedCourt: CourtCorners?
    private var courtFollowTask: Task<Void, Never>?
    private var courtFollowGeneration = 0
    @Published var showRebound = true
    @Published private(set) var markingBounce = false
    @Published private(set) var bounceMeasurement: BounceMeasurement?
    var placingPoint: Bool { marking || aligningCourt || markingBounce }
    @Published var marking = false
    @Published var pointDraft: CGPoint? = CGPoint(x: 0.5, y: 0.5)
    @Published private(set) var pointStatus: String?
    var canPlacePoint: Bool {
        ready && clip != nil && !isPlaying && !isSeeking && (aligningCourt || (marking && canMarkBall && pausedFrameTime != nil) || (markingBounce && canRecordBounce))
    }
    func toggleMarking() {
        discardCourtProposal()
        guard ready, canMarkBall else { return }
        markingBounce = false
        let enable = !marking
        pause()
        refreshStill()
        cancelCourtAlignment()
        pointStatus = nil
        pointDraft = CGPoint(x: 0.5, y: 0.5)
        marking = enable
    }
    @Published private(set) var aligningCourt = false
    @Published private(set) var courtClicks: [CourtCorners.Corner] = []
    @Published private(set) var courtAlignmentIssue: String?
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
    private var issuedFlights: [BallMethod: CourtFlight] = [:]
    private struct CourtRegistration {
        let corners: CourtCorners
        let scene, at: Double
    }
    private var manualCourts: [URL: [CourtRegistration]] = [:]
    @Published private(set) var playerTrails = PlayerTrails(near: [], far: [])
    @Published private(set) var showPlayers = true
    @Published private(set) var showPlayerPoses = true
    @Published var figureMode = PlayerFigureMode.observed
    @Published var poseLead: Double = 3 { didSet { if poseLead != oldValue { checkingPose = nil } } }
    @Published private var preparedPoses: [Double: IssuedPoses] = [:]
    @Published private var checkingPose: PlayerPair? {
        didSet { if checkingPose != oldValue { checkedVideoPose = nil } }
    }
    @Published private(set) var checkedVideoPose: PlayerPair?
    @Published private(set) var poseIssue: String?
    @Published private var poseWorker: PoseWorker?
    private var poseTask: Task<Void, Never>?
    var computingPlayerPose: Bool { poseTask != nil }
    private var poseRequest: PlayerPair?
    private var footPlacementCache: (at: Double, scene: Double, near: [(Double, PlayerPoint)], far: [(Double, PlayerPoint)])?
    var hasPoseModel: Bool { poseWorker != nil }
    private(set) var lastPlayerPaths = PlayerTrails(near: [], far: [])
    private var previousCutoff = -1.0
    private(set) var pausedFrameTime: Double?
    @Published private(set) var pausedFrame: CGImage? {
        didSet { if pausedFrame == nil { pausedFrameTime = nil } }
    }
    @Published private var pausedPose: PlayerPair?
    var measuredPausedPose: Bool { pausedPose != nil && !isPlaying && !isSeeking }
    var modelName: String { method.rawValue }
    private var stillTask: Task<Void, Never>?
    private var motionRows: [PlayerPair] = []
    private var poseRows: [PlayerPair] = []
    private var poseCuts: [Double] = []
    private var models: [BallMethod: BallForecaster] = [:]
    @Published private(set) var frozen: HeldForecast? {
        didSet {
            scoringReview = nil
            clearReviewStrikes()
            markingBounce = false
            bounceMeasurement = nil
            if frozen == nil, checkingPose != nil, oldValue?.matchingPose == checkingPose { checkingPose = nil }
        }
    }
    @Published private(set) var rate: Float = 1
    private var timeline: [BallObservation] = []
    @Published private(set) var trackingEnabled = true
    @Published private(set) var useReviewedMarks = true
    var hasReviewedMarks: Bool { clip?.track != nil || clip?.playerTrack != nil }
    var canMarkBall: Bool { !hasReviewedMarks || useReviewedMarks }
    var usesRawBall: Bool { clip != nil && (!useReviewedMarks || clip?.track == nil) }
    @Published private(set) var scanning = false
    @Published private(set) var scanIssue: String?
    private let chunkLength = 5.0
    private let ballScan = ScanLane()
    private let playerScan = ScanLane()
    private var estimates: [BallObservation] = []
    private var cutTimes: [Double] = []
    private var trackStarts: [Double] = []
    private var playerCutTimes: [Double] = []
    private var playerContinuations: [Int: PlayerMotionScanner.Continuation] = [:]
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
            let hintURL = resources.appendingPathComponent("LocalStudy/ContactTiming.bin")
            if FileManager.default.fileExists(atPath: hintURL.path) {
                do { hintModel = try RacketHitHints(url: hintURL) }
                catch { issue = "Couldn’t load racket timing hints. Manual marking is available." }
            }
            let ranker = resources.appendingPathComponent("BallRanker.json")
            if FileManager.default.fileExists(atPath: ranker.path) {
                do { ballAppearanceModel = try BallAppearanceRanker.load(ranker) }
                catch { issue = "Couldn’t open the ball detector. " + error.localizedDescription }
            }
            let pixels = resources.appendingPathComponent("LocalStudy/VideoBallHeatmap.mlmodelc")
            if ballAppearanceModel != nil, FileManager.default.fileExists(atPath: pixels.path) {
                videoBallScanner = VideoBallHeatmapScanner(modelURL: pixels)
            }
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
            let poseLocations = [resources.appendingPathComponent("LocalStudy"), resources]
            if let url = poseLocations.map({ $0.appendingPathComponent("PlayerPoseForecast.mlmodelc") })
                .first(where: { FileManager.default.fileExists(atPath: $0.path) }) {
                do { poseWorker = try PoseWorker(url) }
                catch { poseIssue = "Couldn’t open the player pose model. " + error.localizedDescription }
            }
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
        figureMode = hasPoseModel ? .predicted : .observed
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
        if rememberWorkspace && hasShotDemo { openShotDemo() }
        else if let first = clips.first { select(first) }
    }

    deinit {
        if let timeToken { player.removeTimeObserver(timeToken) }
        if let endToken { NotificationCenter.default.removeObserver(endToken) }
        for url in scopes { url.stopAccessingSecurityScopedResource() }
    }

    var hasShotDemo: Bool {
        clips.contains { $0.origin == "Match library" && $0.url.lastPathComponent == "nrqXOFp1xJM-p4.mp4" && $0.court != nil }
    }

    var earlyDemoClip: Clip? {
        clips.first { $0.origin == "Match library" && $0.url.lastPathComponent == "nrqXOFp1xJM-p2.mp4" }
    }

    var hasEarlyBallDemo: Bool { earlyDemoClip != nil && specialist != nil && hasBundledTransformer }
    func openEarlyBallDemo() {
        guard let sample = earlyDemoClip, specialist != nil, hasBundledTransformer else { return }
        useReviewedMarks = false
        trackingEnabled = true
        comparingModels = false
        rawLead = 0.5
        method = .transformer
        showObservations = true
        showForecastEndpoint = true
        showInspector = true
        inspectorSubject = .ball
        select(sample, openingAt: 28.0 / 30)
    }

    func openShotDemo(firstBounce: Bool = false) {
        guard let sample = clips.first(where: {
            $0.origin == "Match library" && $0.url.lastPathComponent == "nrqXOFp1xJM-p4.mp4" && $0.court != nil
        }) else { return }
        useReviewedMarks = false
        rawLead = 3  // Switching back to the rally keeps the three-second question.
        trackingEnabled = true
        showObservations = true
        showPlayerPoses = true
        showPlayers = true
        inspectorSubject = firstBounce ? .ball : .players
        if firstBounce { showInspector = true }
        figureMode = hasPoseModel ? .predicted : .observed
        poseLead = 3
        showForecastEndpoint = !firstBounce
        comparingModels = false
        select(sample, openingAt: 8.3)
    }

    func select(_ next: Clip, openingAt: Double? = nil) {
        pause()
        showCourtGuide = false
        reviewingHintAt = nil
        hintWork?.cancel(); hintWork = nil; hintRequest = nil; latestHitHint = nil
        cancelFrameSteps()
        frameStepper = FrameStepper(url: next.url)
        clearForecast()
        audioClockUnavailable = false
        epoch = UUID()
        let loadID = epoch
        seekNumber += 1
        seekDestination = nil
        playerTrails = PlayerTrails(near: [], far: [])
        stillTask?.cancel()
        pausedFrame = nil
        scanning = false
        scanIssue = nil
        clip = next
        resetObservations()
        ready = false
        marking = false
        cancelCourtAlignment()
        isSeeking = false
        frozen = nil
        history = []
        points = []
        time = 0
        duration = 0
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
                let fps = try? await video.load(.nominalFrameRate)
                let displayed = CGRect(origin: .zero, size: natural).applying(transform).standardized.size
                guard displayed.width > 0, displayed.height > 0 else { throw StudioError("Cannot read the movie dimensions.") }
                if useReviewedMarks, let track = next.track, abs(d - track.duration) > 0.25 ||
                    abs(displayed.width - Double(track.width)) > 1 || abs(displayed.height - Double(track.height)) > 1 {
                    throw StudioError("This observation file belongs to a movie with different dimensions or duration.")
                }
                guard epoch == loadID else { return }
                size = displayed
                frameDuration = fps.flatMap { $0.isFinite && $0 > 0 ? 1.0 / Double($0) : nil } ?? 1.0 / 30
                duration = d
                install(AVPlayerItem(asset: asset))
                ready = true
                seek(openingAt ?? (useReviewedMarks ? next.track?.startTime ?? 0 : 0))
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
        markingBounce = false
        discardCourtProposal()
        reviewEndedAtCut = false
        checkingPose = nil
        pausedPose = nil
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
        cancelCourtAlignment()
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
        seekExact(CMTime(value: CMTimeValue((target * 60000).rounded()), timescale: 60000), playAfter: playAfter)
    }

    func viewTargetFrame() {
        guard let targetTime else { return }
        if let held = frozen {
            checkingPose = showPlayerPoses && poseLead == 3 ? held.matchingPose : nil
        }
        seekToTargetFrame(targetTime)
    }

    private func seekToTargetFrame(_ targetTime: Double) {
        guard targetTime <= duration, let frameStepper else { return }
        cancelFrameSteps()
        pause()
        let generation = frameGeneration
        let earlier = CMTime(value: CMTimeValue((targetTime * 1_000_000).rounded(.up)) - 2, timescale: 1_000_000)
        frameWork = Task { [weak self] in
            guard let self else { return }
            defer { if generation == frameGeneration { frameWork = nil } }
            let target = try? await frameStepper.target(from: earlier, direction: .next)
            guard !Task.isCancelled, frameGeneration == generation else { return }
            if let target { seekExact(target) }
            else { seek(targetTime) }
        }
    }

    private func seekExact(_ target: CMTime, playAfter: Bool = false, review: ScoringReview? = nil) {
        discardCourtProposal()
        guard ready else { return }
        if aligningCourt, !courtClicks.isEmpty, abs(target.seconds - time) > 1.0 / 60000 {
            // A camera can pan without cutting. Four corners from different images do not define a camera.
            courtClicks.removeAll()
            courtAlignmentIssue = "The frame changed. Place all four corners on this frame."
            pointDraft = CGPoint(x: 0.5, y: 0.5)
        }
        reviewEndedAtCut = false
        pause()
        clearForecast()
        stillTask?.cancel()
        pausedFrame = nil
        pausedPose = nil
        seekNumber += 1
        let token = seekNumber
        seekDestination = target
        isSeeking = true
        if let held = checkingPose, abs(target.seconds - held.t) > frameDuration + 1e-5 { checkingPose = nil }
        if let frozen, target.seconds < frozen.at { self.frozen = nil }
        scoringReview = review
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
            self.pausedFrameTime = image.actualTime.seconds
            self.pausedFrame = image.image
            self.updateReviewStrikes(at: min(self.time, image.actualTime.seconds))
            guard self.showPlayerPoses else { return }
            let stamp = image.actualTime.seconds
            let target = self.checkingPose
            let prior = self.scannedPoseFrame(at: stamp)
            let pose = try? await PlayerMotionScanner.targetFrame(image.image, at: stamp, prior: prior)
            guard !Task.isCancelled, self.seekNumber == request, !self.isPlaying, self.showPlayerPoses else { return }
            self.pausedPose = pose
            if let target, self.checkingPose == target, abs(target.t - stamp) <= self.frameDuration + 1e-5 {
                self.checkedVideoPose = pose
            }
            self.updatePlayerPoses()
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
        previousBallPaths.removeAll()
        forecastGeneration &+= 1
        pendingForecast = nil
        issuedCutoff = nil
        issuedAnchor = nil
        issuedFlights = [:]
        points = []
        alternatives = [:]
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
                                                         sceneStart: next.sceneStart, methods: next.methods,
                                                         allowEarlyHalf: next.allowEarlyHalf)
                    guard next.generation == self.forecastGeneration, !self.isSeeking, self.frozen == nil,
                          self.time == next.cutoff, self.history == next.observations else { continue }
                    self.publish(paths[self.method] ?? [], at: next.cutoff)
                    if self.comparingModels {
                        // publish already fitted the selected model on this exact prefix.
                        for (kind, path) in paths where kind != self.method {
                            self.issuedFlights[kind] = self.makeFlight(path, at: next.cutoff)
                        }
                        self.alternatives = paths
                    } else {
                        self.alternatives = [:]
                    }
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
        previousBallPaths.removeAll()
        if isPlaying, showsTimedBallTrail, let prior = issuedCutoff, cutoff > prior, cutoff - prior < 0.25 {
            for kind in comparingModels ? availableMethods : [method] {
                previousBallPaths[kind] = movieBallPath(for: kind)
            }
        }
        ballRevisionTime = .now
        issuedCutoff = result.isEmpty ? nil : cutoff
        if let mark = history.last, mark.isVisible, cutoff - mark.time <= 0.4, let x = mark.x, let y = mark.y {
            issuedAnchor = ForecastPoint(horizon: 0, x: x, y: y)
        } else { issuedAnchor = nil }
        // An early image endpoint carries no evidence for the height or time of impact.
        let flight = result.count == 1 && result.first?.horizon == 0.5 ? nil : makeFlight(result, at: cutoff)
        points = result
        issuedFlights = flight.map { [method: $0] } ?? [:]
    }

    func update(at value: Double) {
        guard value.isFinite else { return }
        let dt = value - previousCutoff
        if !isSeeking, isPlaying, frozen == nil, dt > 0.001, dt < 0.25 {
            playerRevisionTime = .now
            lastPlayerPaths = drawnPlayers
        } else if isSeeking || !isPlaying || frozen != nil || dt < 0 || dt >= 0.25 {
            lastPlayerPaths = PlayerTrails(near: [], far: [])
        }
        previousCutoff = value
        time = max(0, min(value, duration))
        let sceneStart = cutTimes.last(where: { $0 <= time }) ?? 0
        let playerStart = playerCutTimes.last(where: { $0 <= time }) ?? 0
        if !isSeeking { prepareTracking(at: time) }
        if let held = frozen {
            let crossedCut = crossesReviewCut(since: held.at)
            if crossedCut || held.at > time {
                reviewEndedAtCut = crossedCut
                frozen = nil
            }
        }
        updateHitHints(at: time)
        if isPlaying { updateReviewStrikes(at: time) }
        else if let stamp = pausedFrameTime { updateReviewStrikes(at: min(stamp, time)) }
        let timingOpen = allowsShotForecast(at: time)
        let impact = timedContact(at: time)
        // Keep the originally issued path available when a later racket contact changes the rally.
        updatePlayerPoses()
        playerTrails = isSeeking || !timingOpen ? PlayerTrails(near: [], far: []) :
            PlayerMotion.forecast(at: time, observations: motionRows, sceneStart: playerStart)
        if playerStart > value - dt { lastPlayerPaths = PlayerTrails(near: [], far: []) }
        if usesRawBall && trackingEnabled {
            // The detector must see the outgoing shot before activation. The learned
            // model still benefits from the incoming history at the same post-hit cutoff.
            let start = ballTrackStart(at: time, since: sceneStart)
            history = timeline.rawForecastInput(at: time, sceneStart: sceneStart, trackStart: start)
            observedBallTrail = Array(rawBallTrail(at: time))
            if let issuedCutoff, issuedCutoff < start { clearForecast() }
        } else {
            history = timeline.recent(at: time, since: sceneStart)
            observedBallTrail = history
        }
        if forecastTiming != .continuous && frozen == nil && !timingOpen { clearForecast(); return }
        if let impact, let issuedCutoff, issuedCutoff <= impact { clearForecast() }
        guard !isSeeking, history.filter({ $0.x != nil }).count >= 2,
              !usesRawBall || !trackingEnabled || !observedBallTrail.isEmpty else { clearForecast(); return }
        if let issuedCutoff, issuedCutoff < sceneStart || issuedCutoff > time { clearForecast() }
        if frozen != nil { return }
        let allowEarly = usesRawBall && trackingEnabled && usesSpecialist && !comparingModels
        if models[method] != nil, comparingModels || isPlaying {
            schedule(ForecastRequest(cutoff: time, sceneStart: sceneStart, observations: history,
                                     methods: comparingModels ? Set(models.keys) : [method],
                                     generation: forecastGeneration, allowEarlyHalf: allowEarly))
            return
        }
        if let model = models[method] {
            do {
                var result = try model.predict(at: time, observations: history, sceneStart: sceneStart)
                if result.isEmpty, allowEarly,
                   let half = try specialist?.earlyPrediction(at: time, observations: history, sceneStart: sceneStart) {
                    publish([half], at: time)
                    return
                }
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
            let source = usesRawBall && trackingEnabled
                ? Array(timeline.observed(since: ballTrackStart(at: time, since: sceneStart), through: time))
                : timeline
            publish(BallHistory.forecast(at: time, observations: source, sceneStart: max(sceneStart, impact?.nextUp ?? sceneStart)), at: time)
        }
    }

    var point: ForecastPoint? {
        if let frozen { return frozen.point }
        if ballView == .shot {
            guard let flight = flight(for: method), let p = flight.landing, flight.duration > flight.age else { return nil }
            return ForecastPoint(horizon: flight.duration - flight.age, x: p.x, y: p.y)
        }
        return points.first { $0.horizon == lead }
    }
    var courtAligned: Bool { courtProjection(at: time) != nil }
    var visibleCourtGuide: CourtAlignmentGuide? {
        guard showCourtGuide, !isPlaying, !isSeeking, !marking, !aligningCourt, !isCheckingPose,
              let layout = proposedCourt ?? courtLayout(at: time) else { return nil }
        return CourtAlignmentGuide(layout, aspect: size.width / size.height)
    }
    var courtCornerName: String { ["far left", "far right", "near left", "near right"][min(courtClicks.count, 3)] }
    var courtAlignmentPrompt: String {
        "Corner \(courtClicks.count + 1) of 4 · Place the \(courtCornerName) service-line and singles-sideline intersection."
    }

    var canFollowCourt: Bool { showCourtGuide && canPreviewCameraChange }

    // Also reachable from Playback when the inspector is closed. The preview still
    // requires an earlier court and never silently commits new geometry.
    var canPreviewCameraChange: Bool {
        guard ready, !isPlaying, !isSeeking, !marking, !aligningCourt,
              !isCheckingPose, frozen == nil, let layout = courtLayout(at: time) else { return false }
        return time - (layout.referenceTime ?? layout.start ?? 0) >= frameDuration * 0.9
    }

    func previewCameraChange() {
        guard canPreviewCameraChange, !courtFollowBusy else { return }
        inspectorSubject = .ball
        showInspector = true
        showCourtGuide = true
        followCourt()
    }

    func discardCourtProposal() {
        courtFollowGeneration += 1
        courtFollowTask?.cancel()
        courtFollowTask = nil
        proposedCourt = nil
        courtFollowNote = nil
        courtFollowBusy = false
    }

    func followCourt() {
        guard canFollowCourt, let clip, let base = courtLayout(at: time) else { return }
        discardCourtProposal()
        let token = courtFollowGeneration, stamp = time, step = frameDuration
        let url = clip.url, ratio = size.width / size.height
        courtFollowBusy = true
        courtFollowTask = Task { [weak self] in
            // Decode and compare just the reference and the paused movie frame on a worker.
            let worker = Task.detached(priority: .utility) {
                try await CourtImageAlignment.follow(base, in: url, at: stamp, frameDuration: step, aspect: ratio)
            }
            let proposed = await withTaskCancellationHandler(operation: { try? await worker.value },
                                                             onCancel: { worker.cancel() })
            guard let self, !Task.isCancelled, token == courtFollowGeneration else { return }
            courtFollowBusy = false
            courtFollowTask = nil
            guard canFollowCourt, self.clip?.id == clip.id, abs(time-stamp)<1e-5, courtLayout(at: time)==base else { return }
            proposedCourt = proposed
            courtFollowNote = proposed == nil
                ? "Couldn’t match this view. Place the four service-line corners again."
                : "Check the dashed lines against the paint. Use this alignment if they match."
        }
    }

    func acceptCourtProposal() {
        guard canFollowCourt, let clip, let layout = proposedCourt, layout.referenceTime == time else { return }
        let scene = cutTimes.last { $0 <= time } ?? 0
        manualCourts[clip.id, default: []].removeAll { $0.scene == scene && $0.at == time }
        manualCourts[clip.id, default: []].append(.init(corners: layout, scene: scene, at: time))
        discardCourtProposal()
        courtFollowNote = "Court alignment updated at this frame."
        clearForecast()
        update(at: time)
    }

    func startCourtAlignment() {
        guard ready, !isSeeking else { return }
        markingBounce = false
        showCourtGuide = false
        pause()
        refreshStill()
        marking = false
        courtClicks = []
        courtAlignmentIssue = nil
        pointStatus = nil
        pointDraft = CGPoint(x: 0.5, y: 0.5)
        aligningCourt = true
    }

    func cancelCourtAlignment() {
        aligningCourt = false
        pointStatus = nil
        courtClicks = []
        courtAlignmentIssue = nil
    }

    func alignCourt(x: Double, y: Double) {
        guard aligningCourt, canPlacePoint, let clip, (0...1).contains(x), (0...1).contains(y) else { return }
        if courtClicks.contains(where: { hypot(($0.x - x) * size.width, ($0.y - y) * size.height) < 1 }) {
            courtAlignmentIssue = "That corner is already marked. Move the point to the next intersection."
            return
        }
        courtAlignmentIssue = nil
        courtClicks.append(.init(x: x, y: y))
        guard courtClicks.count == 4 else { return }
        let court = CourtCorners(corners: courtClicks, serviceLines: true, referenceTime: time)
        guard CourtProjection(court, aspect: size.width / size.height) != nil else {
            courtClicks.removeLast()
            courtAlignmentIssue = "Those corners do not form the service boxes. Correct the near right corner or undo an earlier corner."
            return
        }
        let scene = cutTimes.last { $0 <= time } ?? 0
        manualCourts[clip.id, default: []].removeAll { $0.scene == scene && $0.at == time }
        manualCourts[clip.id, default: []].append(CourtRegistration(corners: court, scene: scene, at: time))
        cancelCourtAlignment()
        pointStatus = "Four corners placed. Court aligned."
        frozen = nil
        clearForecast()
        update(at: time)
    }

    func undoCourtCorner() {
        guard aligningCourt, canPlacePoint, let previous = courtClicks.popLast() else { return }
        courtAlignmentIssue = nil
        pointDraft = CGPoint(x: previous.x, y: previous.y)
    }

    func flight(for kind: BallMethod) -> CourtFlight? {
        if let frozen { return frozen.flights[kind] }
        return issuedFlights[kind]
    }

    func courtLayout(at cutoff: Double) -> CourtCorners? {
        guard cutoff.isFinite, let clip else { return nil }
        let scene = cutTimes.last { $0 <= cutoff } ?? 0
        // Rewinding must reproduce the geometry known at that cutoff. A later manual
        // realignment may reflect a camera pan within the same shot.
        let manual = manualCourts[clip.id]?.filter { $0.scene == scene && $0.at <= cutoff }
            .max { $0.at < $1.at }?.corners
        if let manual { return manual.available(at: cutoff, sceneStart: scene, duration: duration) ? manual : nil }
        guard let layout = clip.court, layout.available(at: cutoff, sceneStart: scene, duration: duration)
        else { return nil }
        return layout
    }

    private func courtProjection(at cutoff: Double) -> CourtProjection? {
        courtLayout(at: cutoff).flatMap { CourtProjection($0, aspect: size.width / size.height) }
    }

    private func makeFlight(_ points: [ForecastPoint], at cutoff: Double) -> CourtFlight? {
        guard !points.isEmpty else { return nil }
        let scene = cutTimes.last { $0 <= cutoff } ?? 0
        let impact = timedContact(at: cutoff)
        let start = ballTrackStart(at: cutoff, since: max(scene, impact?.nextUp ?? scene))
        let marks = timeline.observed(since: max(start, cutoff - 0.8), through: cutoff)
        return CourtFlight.fit(observations: Array(marks), issued: points, cutoff: cutoff,
                               projection: courtProjection(at: cutoff))
    }

    private func ballTrackStart(at position: Double, since sceneStart: Double) -> Double {
        var lo = 0, hi = trackStarts.count
        while lo < hi {
            let mid = lo + (hi - lo) / 2
            if trackStarts[mid] <= position { lo = mid + 1 } else { hi = mid }
        }
        return lo > 0 ? max(trackStarts[lo - 1], sceneStart) : sceneStart
    }

    func beginsNewBallTrack(after previous: Double, at position: Double) -> Bool {
        usesRawBall && ballTrackStart(at: position, since: 0) > previous
    }

    func rawBallTrail(at position: Double) -> ArraySlice<BallObservation> {
        guard position.isFinite, !isSeeking else { return [] }
        let scene = cutTimes.last(where: { $0 <= position }) ?? 0
        let start = max(ballTrackStart(at: position, since: scene), position - 0.5)
        let trail = timeline.observed(since: start, through: position)
        return trail.last.map { position - $0.time <= 0.18 } == true ? trail : []
    }

    // Read the displayed camera shot at its own movie time even between forecast updates.
    func displayedObservationTrail(at position: Double) -> ArraySlice<BallObservation> {
        guard position.isFinite, !isSeeking else { return [] }
        if usesRawBall && trackingEnabled { return rawBallTrail(at: position) }
        let start = cutTimes.last(where: { $0 <= position }) ?? 0
        return timeline.observed(since: max(start, position - 1 - 1e-5), through: position).suffix(8)
    }
    var targetTime: Double? { point.map { (frozen?.at ?? issuedCutoff ?? time) + $0.horizon } }

    var missingBallForecastReason: String? {
        guard ready, !isSeeking, points.isEmpty, frozen == nil else { return nil }
        if forecastTiming != .continuous && !allowsShotForecast(at: time) { return nil }
        let scene = cutTimes.last(where: { $0 <= time }) ?? 0
        if usesRawBall && !trackingEnabled && history.filter(\.isVisible).count < 2 {
            return "Ball detection is off. Enable it or add ball marks."
        }
        if time - scene < 1 - 0.00001 {
            if usesRawBall && trackingEnabled && usesSpecialist && !comparingModels && lead == 0.5 && showsTimedBallTrail {
                return "The half-second forecast needs three spaced ball detections in this camera shot."
            }
            return "Longer ball forecasts need one second of this camera shot."
        }
        if usesRawBall && trackingEnabled {
            if history.isEmpty && !finishedScans(at: time) { return "Reading ball positions around this frame…" }
            if history.isEmpty { return "Too few connected ball positions near this frame for a forecast." }
        } else if history.filter(\.isVisible).count < 2 { return "The model needs more recent visible ball marks." }
        return "Waiting for the ball forecast."
    }

    // Navigation only. Show no future coordinates on this frame and never feed this search
    // into inference. After a user clicks, the movie moves and forecasts at the new cutoff.
    var nextTrackableBallTime: Double? {
        guard forecastTiming == .continuous, ready, !isSeeking, !isPlaying, frozen == nil, usesRawBall && trackingEnabled,
              point == nil else { return nil }
        let start = time + frameDuration * 0.5, end = min(time + 10, duration - lead)
        guard start < end else { return nil }
        for mark in timeline.observed(since: start, through: end) where mark.isVisible {
            let scene = cutTimes.last(where: { $0 <= mark.time }) ?? 0
            let rows = timeline.rawForecastInput(at: mark.time, sceneStart: scene,
                                                 trackStart: ballTrackStart(at: mark.time, since: scene))
            let full = BallForecaster.inputRows(at: mark.time, observations: rows, sceneStart: scene) != nil
            let half = showsTimedBallTrail && lead == 0.5 && usesSpecialist && !comparingModels
                && BallForecaster.earlyHalfRows(at: mark.time, observations: rows, sceneStart: scene) != nil
            if full || half {
                return mark.time
            }
        }
        return nil
    }

    func goToNextTrackableBall() {
        guard let nextTrackableBallTime else { return }
        seekToTargetFrame(nextTrackableBallTime)
    }

    var ballReviewLead: Double { lead >= 1 ? lead : 3 }
    var canCheckBallTrail: Bool {
        guard ready, !isSeeking, !isCheckingPose, frozen == nil, let at = issuedCutoff,
              at + ballReviewLead <= duration else { return false }
        return points.contains { $0.horizon == ballReviewLead }
    }

    // Compare actual issue times. The latest pose sample can lag the ball clock,
    // even when both displayed lead selectors say three seconds.
    private func matchingPose(at cutoff: Double, horizon: Double) -> PlayerPair? {
        guard horizon == 3, poseLead == 3, !isCheckingPose, let pose = predictedPose,
              abs(pose.t - (cutoff + horizon)) < 1e-7 else { return nil }
        return pose
    }

    var canCheckTogether: Bool {
        guard canCheckBallTrail, showsTimedBallTrail, let at = issuedCutoff else { return false }
        return matchingPose(at: at, horizon: ballReviewLead) != nil
    }

    private func crossesReviewCut(since start: Double) -> Bool {
        [cutTimes, poseCuts, playerCutTimes].contains { cuts in
            cuts.contains { start < $0 && $0 <= time }
        }
    }

    @Published private var reviewEndedAtCut = false
    var isCombinedReview: Bool { isCheckingPose && frozen?.matchingPose == checkingPose }
    var isLaterBallFrame: Bool { frozen.map { time - $0.at >= frameDuration } ?? false }
    var showsMovieBall: Bool { !isCheckingPose || isCombinedReview }
    var showsMovieFigures: Bool { showPlayerPoses && (!isLaterBallFrame || isCombinedReview) }

    func movieBallPath(for method: BallMethod) -> [ForecastPoint] {
        guard !isSeeking, showsMovieBall else { return [] }
        if let held = frozen, crossesReviewCut(since: held.at) { return [] }
        return comparingModels ? path(for: method) : ballTrail
    }

    var reviewDescription: String? {
        let subject: String, start: Double, target: Double
        if let held = frozen, isLaterBallFrame || isCombinedReview {
            subject = (isCombinedReview ? "Ball and players" : "Ball only") + " · " + held.observationSource
            start = held.at
            target = start + held.point.horizon
        } else if let pose = checkingPose {
            subject = "Players only"
            start = pose.t - poseLead
            target = pose.t
        } else { return reviewEndedAtCut ? "Review ended at a camera cut. The original forecast belongs to the previous shot." : nil }
        return "\(subject) · \(StudioClock.time(start, precise: true)) → \(StudioClock.time(target, precise: true)). Forecasts stay in the original image coordinates. Camera movement can shift the scene."
    }

    func checkBallTrail(alsoCheckPose: Bool = true) {
        guard canCheckBallTrail else { return }
        let pair = alsoCheckPose && canCheckTogether
        pause()
        lead = ballReviewLead
        showForecastEndpoint = true
        pin(includePose: pair)
        if frozen != nil { viewTargetFrame() }
    }

    // Only offer real issued whole-second positions that are reachable inside this shot.
    var heldReviewSeconds: [Double] {
        guard showsTimedBallTrail, let held = frozen, held.point.horizon >= 2 else { return [] }
        let nextCut = cutTimes.first(where: { $0 > held.at }) ?? .infinity
        return held.ball.map(\.horizon).filter {
            $0 >= 1 && $0.rounded() == $0 && held.at + $0 < nextCut && held.at + $0 <= duration
        }
    }

    func viewHeldSecond(_ seconds: Double) {
        guard heldReviewSeconds.contains(seconds), let held = frozen else { return }
        if seconds == held.point.horizon { viewTargetFrame(); return }
        checkingPose = nil // A pose scored at three seconds cannot be shown as a one-second pose.
        seekToTargetFrame(held.at + seconds)
    }

    var heldCursorElapsed: Double? {
        guard !isSeeking, showsTimedBallTrail, let held = frozen, !crossesReviewCut(since: held.at) else { return nil }
        guard let stamp = isPlaying ? time : pausedFrameTime else { return nil }
        let elapsed = stamp - held.at
        return elapsed >= frameDuration * 0.5 && elapsed < held.point.horizon - frameDuration * 0.5 ? elapsed : nil
    }

    var heldCursor: (elapsed: Double, point: CGPoint)? {
        guard let t = heldCursorElapsed else { return nil }
        let knots = movieBallPath(for: method).map { p in
            RibbonKnot(time: p.horizon, point: CGPoint(x: p.x * size.width, y: p.y * size.height))
        }
        let paths = ForecastRibbon.runs(knots, schedule: [0] + Self.leads).map(ForecastRibbon.samples)
        guard let p = ForecastRibbon.position(at: t, in: paths) else { return nil }
        return (t, CGPoint(x: p.x / size.width, y: p.y / size.height))
    }

    // Keep raw detections, reviewed positions and viewer edits distinct even when all
    // three could supply a mark on this movie. An explicitly invisible edit wins too.
    var heldBallFrame: HeldBallFrame? {
        guard !isPlaying, !comparingModels, !aligningCourt, !marking, !markingBounce, showObservations,
              let cursor = heldCursor, let stamp = pausedFrameTime, let clip else { return nil }
        let match: (BallObservation, HeldBallFrame.Source)?
        if canMarkBall, let edit = HeldBallFrame.exactMark(changedMarks[clip.id] ?? [], at: stamp) {
            match = (edit, .manual)
        } else if usesRawBall {
            match = trackingEnabled ? HeldBallFrame.exactMark(estimates, at: stamp).map { ($0, .detector) } : nil
        } else {
            match = HeldBallFrame.exactMark(clip.track?.observations ?? [], at: stamp).map { ($0, .reviewed) }
        }
        guard let (mark, source) = match, mark.isVisible, let x = mark.x, let y = mark.y else { return nil }
        return HeldBallFrame(stamp: stamp, elapsed: cursor.elapsed, predicted: cursor.point, measured: CGPoint(x: x, y: y),
                             pixels: hypot((cursor.point.x-x)*size.width, (cursor.point.y-y)*size.height), source: source)
    }

    var heldBallReview: BallTrailReview? {
        guard ready, !isSeeking, let held = frozen, showsTimedBallTrail,
              time >= held.at, !crossesReviewCut(since: held.at)
        else { return nil }
        let elapsed = min(time - held.at, held.point.horizon)
        let dots = timeline.observed(since: held.at.nextUp, through: min(time, held.at + held.point.horizon))
            .compactMap { mark -> RibbonKnot? in
                guard mark.isVisible, let x = mark.x, let y = mark.y else { return nil }
                return RibbonKnot(time: mark.time - held.at, point: CGPoint(x: x, y: y))
            }
        return BallTrailReview(knots: held.ball.map {
            RibbonKnot(time: $0.horizon, point: CGPoint(x: $0.x, y: $0.y))
        }, marks: dots, through: elapsed, schedule: [0] + Self.leads, imageSize: size)
    }

    // Keep the original issuing frame on hold. Reveal later marks only as playback reaches them.
    var heightPlotMarks: ArraySlice<BallObservation> {
        guard ready, !isSeeking else { return [] }
        let cutoff = frozen?.at ?? issuedCutoff ?? time
        let scene = cutTimes.last(where: { $0 <= cutoff }) ?? 0
        let start = max(usesRawBall ? ballTrackStart(at: cutoff, since: scene) : scene, cutoff - 1)
        if scoringReview != nil && completedReview == nil { return [] }
        let observedThrough = displayedScoringMark?.time ?? time
        let end = frozen == nil ? cutoff : min(observedThrough, max(cutoff + lead, scoringMark?.time ?? cutoff))
        var low = 0, high = timeline.count
        while low < high {
            let mid = low + (high - low) / 2
            if timeline[mid].time < start { low = mid + 1 } else { high = mid }
        }
        return timeline[low...].prefix { $0.time <= end }
    }

    var ballTrail: [ForecastPoint] {
        if let frozen { return frozen.ball }
        if hasEarlyHalfPoint { return showsTimedBallTrail && lead == 0.5 ? points : [] }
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
        return livePlayers
    }

    var livePlayers: PlayerTrails {
        return livePlayers(at: time)
    }

    func livePlayers(at position: Double) -> PlayerTrails {
        guard position.isFinite, !isSeeking, allowsShotForecast(at: position) else { return PlayerTrails(near: [], far: []) }
        let start = playerCutTimes.last(where: { $0 <= position }) ?? 0
        let cached = time <= position && position - time <= 0.22 && start <= time
        let paths = cached ? playerTrails : PlayerMotion.forecast(at: position, observations: motionRows, sceneStart: start)
        return placingFigures(on: anchoredPlayers(paths, at: cached ? time : position), at: position)
    }

    private func placingFigures(on trails: PlayerTrails, at position: Double) -> PlayerTrails {
        guard usesRawPlayers, showPlayerPoses, figureMode == .predicted, !isCheckingPose else { return trails }
        let row = playerPoseFrame(at: position)
        let issued = row.flatMap { obs in preparedPoses[obs.t].flatMap { $0.observation == obs ? $0 : nil } }
        if let issued, issued.result.near.count == 3, issued.result.far.count == 3 {
            return issued.result.placing(trails, from: issued.observation)
        }
        // Foot placement needs only the tracked feet. Losing the person's joints for one
        // image must not silently switch their trail to a different three-second estimator.
        var placed = trails
        if let fit = poseWorker?.footPlacement, let i = poseIndex(at: position) {
            let anchor = poseRows[i], scene = poseCuts.last { $0 <= position } ?? 0
            if anchor.t >= scene && position-anchor.t <= 0.4 {
                if footPlacementCache?.at != anchor.t || footPlacementCache?.scene != scene {
                    var first=i
                    while first>0 && poseRows[first-1].t >= max(scene,anchor.t-30) { first -= 1 }
                    let prefix = Array(poseRows[first...i])
                    let motion = PlayerMotion.forecast(at: anchor.t, observations: prefix, sceneStart: scene)
                    func anchors(_ path: [PlayerPrediction], near: Bool) -> [(Double, PlayerPoint)] {
                        path.filter { PlayerPoseTransformer.horizons.contains($0.horizon) }.map {
                            ($0.horizon, fit.correct(PlayerPoint(x:$0.x,y:$0.y), horizon:$0.horizon,
                                near:near, at:anchor.t, rows:prefix, since:scene))
                        }
                    }
                    footPlacementCache = (anchor.t,scene,anchors(motion.near,near:true),anchors(motion.far,near:false))
                }
                if let saved=footPlacementCache {
                    placed = PlayerTrails(near: PlayerPoseForecasts.align(trails.near, anchors:saved.near, foot:anchor.near),
                                          far: PlayerPoseForecasts.align(trails.far, anchors:saved.far, foot:anchor.far))
                }
            }
        }
        guard let issued else { return placed }
        // Use the original intermediate knots for sides with complete body forecasts.
        let posed = issued.result.placing(trails, from: issued.observation)
        return PlayerTrails(near: issued.result.near.count == 3 ? posed.near : placed.near,
                            far: issued.result.far.count == 3 ? posed.far : placed.far)
    }

    func playerPoseFrame(at position: Double) -> PlayerPair? {
        if !isPlaying, !isSeeking, let pausedPose, pausedPose.t <= position + 1e-7,
           position - pausedPose.t < frameDuration + 1e-7 { return pausedPose }
        return scannedPoseFrame(at: position)
    }

    private func scannedPoseFrame(at position: Double) -> PlayerPair? {
        guard position.isFinite, !isSeeking, let index = poseIndex(at: position) else { return nil }
        let frame = poseRows[index]
        let sceneStart = poseCuts.last { $0 <= position } ?? 0
        return position - frame.t <= 0.22 && frame.t >= sceneStart ? frame : nil
    }

    private func poseIndex(at position: Double) -> Int? {
        var low = 0, high = poseRows.count
        while low < high {
            let middle = (low + high) / 2
            if poseRows[middle].t <= position { low = middle + 1 } else { high = middle }
        }
        return low > 0 ? low - 1 : nil
    }

    var isCheckingPose: Bool { checkingPose != nil }
    var predictedPose: PlayerPair? { predictedPose(at: time) }

    func predictedPose(at position: Double) -> PlayerPair? {
        guard showPlayerPoses, !isSeeking else { return nil }
        if let checkingPose { return checkingPose }
        guard allowsShotForecast(at: position) else { return nil }
        // A prepared result becomes visible only when its exact source sample is the
        // most recent observation in the displayed frame's shot. A missing player stays missing.
        guard let row = playerPoseFrame(at: position), allowsShotForecast(at: row.t), let issued = preparedPoses[row.t],
              issued.observation == row else { return nil }
        return issued.frame(lead: poseLead)
    }
    var canCheckPose: Bool { predictedPose.map { $0.t <= duration } == true }

    func checkPose(alsoCheckBall: Bool = true) {
        guard checkingPose == nil, let prediction = predictedPose, prediction.t <= duration else { return }
        if alsoCheckBall && canCheckTogether { checkBallTrail(); return }
        frozen = nil
        checkedVideoPose = nil
        checkingPose = prediction
        seekToTargetFrame(prediction.t)
    }

    func returnToPose() {
        guard let prediction = checkingPose else { return }
        if isCombinedReview { frozen = nil }
        checkingPose = nil
        seek(prediction.t - poseLead)
    }

    private func updatePlayerPoses() {
        if let held = checkingPose, crossesReviewCut(since: held.t - poseLead) {
            reviewEndedAtCut = true
            checkingPose = nil
        }
        guard showPlayerPoses, !isSeeking, allowsShotForecast(at: time), let worker = poseWorker else {
            poseTask?.cancel()
            poseTask = nil
            poseRequest = nil
            return
        }
        var candidates = [playerPoseFrame(at: time)].compactMap { $0 }.filter { allowsShotForecast(at: $0.t) }
        if isPlaying && forecastTiming == .continuous {
            // Prepare up to three decoded 5 Hz samples ahead. Inference below ends each
            // input at that sample. The renderer independently checks the actual playback PTS.
            let first = (poseIndex(at: time) ?? -1) + 1
            candidates += poseRows[first...].prefix(3).prefix { $0.t <= time + 0.65 }
        }
        guard let current = candidates.first(where: {
            ($0.nearPose != nil || $0.farPose != nil) && preparedPoses[$0.t]?.observation != $0
        }), let index = poseIndex(at: current.t) else { return }
        guard poseRequest != current else { return }
        poseTask?.cancel()
        poseRequest = current
        let start = poseCuts.last { $0 <= current.t } ?? 0
        var first = index
        // The joint network reads one second. Foot placement also uses up to 30 seconds
        // of earlier positions to estimate where the player recovers between shots.
        while first > 0 && poseRows[first-1].t >= max(start, current.t-30) { first -= 1 }
        var prefix = Array(poseRows[first...index])
        // An exact paused-frame Vision measurement can share the 5 Hz scanner's
        // timestamp while carrying different joints. Forecast from the displayed observation.
        if prefix.last?.t == current.t { prefix[prefix.count-1] = current }
        else { prefix.append(current) }
        poseTask = Task { [weak self] in
            guard !Task.isCancelled else { return }
            do {
                let result = try await worker.run(prefix, at: current.t, since: start)
                guard !Task.isCancelled, let self, self.poseRequest == current else { return }
                var kept = self.preparedPoses.filter { $0.key >= self.time - 0.5 && $0.key <= self.time + 0.65 }
                kept[current.t] = IssuedPoses(observation: current, result: result)
                self.preparedPoses = kept
                self.poseTask = nil
                self.poseRequest = nil
                if self.poseIssue != nil { self.poseIssue = nil }
                self.updatePlayerPoses()
            } catch {
                guard !Task.isCancelled, let self else { return }
                self.poseTask = nil
                self.poseIssue = "Couldn’t forecast player poses. " + error.localizedDescription
            }
        }
    }

    private func anchoredPlayers(_ trails: PlayerTrails, at cutoff: Double) -> PlayerTrails {
        var low = 0, high = motionRows.count
        while low < high {
            let mid = low + (high - low) / 2
            if motionRows[mid].t <= cutoff { low = mid + 1 } else { high = mid }
        }
        let earliest = max(playerCutTimes.last(where: { $0 <= cutoff }) ?? 0, cutoff - 0.4)
        func anchored(_ path: [PlayerPrediction], key: KeyPath<PlayerPair, PlayerPoint?>) -> [PlayerPrediction] {
            guard !path.isEmpty, low > 0 else { return [] }
            for row in motionRows[..<low].reversed() {
                if row.t < earliest { break }
                if let foot = row[keyPath: key] {
                    return [PlayerPrediction(horizon: 0, x: foot.x, y: foot.y)] + path
                }
            }
            return []
        }
        return PlayerTrails(near: anchored(trails.near, key: \.near), far: anchored(trails.far, key: \.far))
    }

    func hold() {
        if frozen != nil { frozen = nil; update(at: time); return }
        pin(includePose: showsTimedBallTrail)
    }

    private func pin(includePose: Bool) {
        discardCourtProposal()
        guard !isCheckingPose else { return }
        guard let point, let cutoff = issuedCutoff else { return }
        let sceneStart = playerCutTimes.last { $0 <= cutoff } ?? 0
        let people = cutoff == time ? drawnPlayers : placingFigures(on:
            anchoredPlayers(PlayerMotion.forecast(at: cutoff, observations: motionRows, sceneStart: sceneStart), at: cutoff), at: cutoff)
        let paths = Dictionary(uniqueKeysWithValues: alternatives.keys.map { ($0, path(for: $0)) })
        let pose = includePose ? matchingPose(at: cutoff, horizon: point.horizon) : nil
        frozen = HeldForecast(matchingPose: pose, observationSource: observationsLabel,
                              at: cutoff, point: point, ball: ballTrail, players: people,
                              alternatives: paths, flights: issuedFlights)
    }

    var canCheckFirstBounce: Bool {
        guard ballView == .shot, ready, !isSeeking, !isCheckingPose,
              let at = frozen?.at ?? issuedCutoff, let point else { return false }
        return point.horizon > 0 && at + point.horizon <= duration
    }

    func checkFirstBounce() {
        guard canCheckFirstBounce else { return }
        pause()
        marking = false
        cancelCourtAlignment()
        if frozen == nil { pin(includePose: false) }
        guard frozen != nil else { return }
        pointDraft = CGPoint(x: 0.5, y: 0.5)
        markingBounce = true
        viewTargetFrame()
    }

    func cancelBounceMark() { markingBounce = false }

    var bounceOverlay: BounceMeasurement? {
        guard !isSeeking, !isPlaying, !markingBounce, ballView == .shot,
              let stamp = pausedFrameTime, let result = bounceMeasurement,
              abs(stamp - result.stamp) < 1e-6 else { return nil }
        return result
    }

    private var canRecordBounce: Bool {
        guard ballView == .shot, ready, !isSeeking, !isPlaying, let held = frozen,
              let stamp = pausedFrameTime, stamp.isFinite, stamp > held.at,
              !crossesReviewCut(since: held.at) else { return false }
        return ![cutTimes, poseCuts, playerCutTimes].contains { $0.contains { held.at < $0 && $0 <= stamp } }
    }

    func placePoint(x: Double, y: Double) {
        if markingBounce {
            guard canRecordBounce, let held = frozen, let stamp = pausedFrameTime,
                  (0...1).contains(x), (0...1).contains(y) else { return }
            let p = held.point
            bounceMeasurement = BounceMeasurement(stamp: stamp, ground: CGPoint(x: x, y: y),
                predicted: CGPoint(x: p.x, y: p.y), pixels: hypot((x-p.x)*size.width, (y-p.y)*size.height),
                timing: held.at + p.horizon - stamp)
            markingBounce = false
        } else if aligningCourt { alignCourt(x: x, y: y) }
        else { mark(x: x, y: y) }
    }

    func mark(x: Double, y: Double) {
        guard marking, canMarkBall, ready, !isSeeking, !isPlaying, let clip,
              (0...1).contains(x), (0...1).contains(y) else { return }
        guard let stamp = pausedFrameTime, stamp.isFinite else { return }
        let mark = BallObservation(time: stamp, x: x, y: y)
        pointStatus = "Ball marked at " + StudioClock.time(stamp, precise: true) + "."
        var manual = changedMarks[clip.id] ?? []
        manual.removeAll { abs($0.time - mark.time) < 0.001 }
        manual.append(mark)
        changedMarks[clip.id] = manual.sorted { $0.time < $1.time }
        rebuildTimeline()
        update(at: time)
    }

    private func rebuildTimeline() {
        guard let clip else { return }
        if usesRawBall && (!canMarkBall || changedMarks[clip.id, default: []].isEmpty) {
            timeline = trackingEnabled ? estimates : []
            return
        }
        let savedRows = useReviewedMarks ? clip.track?.observations ?? [] : []
        let raw = savedRows + (usesRawBall && trackingEnabled ? estimates : [])
        var byTime = Dictionary(raw.map { ($0.time, $0) }, uniquingKeysWith: { _, last in last })
        if canMarkBall {
            for mark in changedMarks[clip.id] ?? [] { byTime[mark.time] = mark }
        }
        timeline = byTime.values.sorted { $0.time < $1.time }
    }

    private func resetObservations() {
        footPlacementCache = nil
        reviewEndedAtCut = false
        poseTask?.cancel()
        poseTask = nil
        poseRequest = nil
        preparedPoses = [:]
        checkingPose = nil
        for lane in [ballScan, playerScan] { lane.cancel(); lane.complete.removeAll() }
        estimates = []
        trackStarts = []
        playerContinuations.removeAll()
        motionRows = useReviewedMarks ? clip?.playerTrack?.observations ?? [] : []
        poseRows = []
        poseCuts = []
        pausedPose = nil
        cutTimes = useReviewedMarks ? Array(Set((clip?.track?.cuts ?? []) + (clip?.playerTrack?.cuts ?? []))).sorted() : []
        playerCutTimes = cutTimes
        observedBallTrail = []
        lastPlayerPaths = PlayerTrails(near: [], far: [])
        syncScanStatus()
        rebuildTimeline()
    }

    func setUseReviewedMarks(_ enabled: Bool) {
        guard useReviewedMarks != enabled else { return }
        useReviewedMarks = enabled
        frozen = nil
        marking = false
        pointStatus = nil
        clearForecast()
        resetObservations()
        update(at: time)
    }

    func setTracking(_ enabled: Bool) {
        guard trackingEnabled != enabled else { return }
        trackingEnabled = enabled
        ballScan.cancel()
        syncScanStatus()
        frozen = nil
        clearForecast()
        rebuildTimeline()
        update(at: time)
    }

    func setPlayers(_ enabled: Bool) {
        guard showPlayers != enabled else { return }
        showPlayers = enabled
        if !needsPlayerScan { playerScan.cancel() }
        syncScanStatus()
        update(at: time)
    }

    func setPlayerPoses(_ enabled: Bool) {
        guard showPlayerPoses != enabled else { return }
        showPlayerPoses = enabled
        if !enabled { checkingPose = nil }
        if enabled && !isPlaying { refreshStill() }
        if !needsPlayerScan { playerScan.cancel() }
        syncScanStatus()
        update(at: time)
    }

    private var usesRawPlayers: Bool { !useReviewedMarks || clip?.playerTrack == nil }
    private var needsPlayerScan: Bool { showPlayerPoses || (showPlayers && usesRawPlayers) }

    // The current shot may already be complete while the decoder prefetches the next five seconds.
    func finishedScans(at position: Double) -> Bool {
        guard ready, position.isFinite, position >= 0, position < duration else { return false }
        let chunk = Int(position / chunkLength)
        return (!usesRawBall || !trackingEnabled || ballScan.complete.contains(chunk))
            && (!needsPlayerScan || playerScan.complete.contains(chunk))
    }

    private func syncScanStatus() {
        let busy = ballScan.active != nil || playerScan.active != nil
        let issues = [ballScan.issue, playerScan.issue].compactMap { $0 }.joined(separator: "\n")
        if scanning != busy { scanning = busy }
        let issue = issues.isEmpty ? nil : issues
        if scanIssue != issue { scanIssue = issue }
    }

    private func prepareTracking(at position: Double) {
        guard ready, let clip, position < duration else { return }
        let chunk = Int(position / chunkLength)
        if trackingEnabled && usesRawBall { scheduleScan(ballScan, clip: clip, chunk: chunk) }
        if needsPlayerScan { scheduleScan(playerScan, clip: clip, chunk: chunk) }
    }

    // Decode the current chunk first, then prefetch its neighbor. Each lane can finish or
    // fail independently. A seek or source change discards obsolete work before publishing.
    private func scheduleScan(_ lane: ScanLane, clip: Clip, chunk: Int) {
        // On a jump to the beginning of a chunk, pose history may live entirely
        // in its predecessor. Fill that observed prefix before prefetching the future.
        let previousNeeded = lane === playerScan && chunk > 0 && time - Double(chunk)*chunkLength < 1.25
        let order = previousNeeded ? [chunk, chunk-1, chunk+1] : [chunk, chunk+1]
        guard lane.issue == nil, let next = order.first(where: {
            Double($0) * chunkLength < duration && !lane.complete.contains($0)
        }), next != lane.active else { return }
        lane.cancel()
        lane.active = next
        syncScanStatus()
        let isBall = lane === ballScan
        let start = Double(next) * chunkLength
        let warmup = max(0, start - 1)
        let end = min(duration, start + chunkLength)
        let clipID = epoch
        lane.task = Task { [weak self] in
            do {
                if isBall {
                    let publish: @MainActor @Sendable (BallScan, Double) -> Void = { [weak self] scan, through in
                        guard !Task.isCancelled, let self, self.epoch == clipID, self.ballScan.active == next,
                              start <= self.time, self.time < end, through >= start else { return }
                        self.receiveBallTrack(scan, from: start, until: min(end, through.nextUp))
                        self.update(at: self.time)
                    }
                    let scan: BallScan
                    if let videoBallScanner = self?.videoBallScanner, let ranker = self?.ballAppearanceModel {
                        scan = try await videoBallScanner.track(url: clip.url, from: warmup, duration: end - warmup,
                                                               ranker: ranker, progress: { await publish($0, $1) })
                    } else {
                        scan = try await VisionBallScanner.scan(movieURL: clip.url, from: warmup, duration: end - warmup,
                                                               appearanceModel: self?.ballAppearanceModel, progress: { await publish($0, $1) })
                    }
                    guard !Task.isCancelled, let self, self.epoch == clipID else { return }
                    self.receiveBallTrack(scan, from: start, until: end)
                } else {
                    let result = try await PlayerMotionScanner.scanChunk(movieURL: clip.url, from: start, until: end,
                            continuing: self?.playerContinuations[next]) { [weak self] partial in
                        guard !Task.isCancelled, let self, self.epoch == clipID, self.playerScan.active == next,
                              let last = partial.observations.last?.t, last >= start else { return }
                        self.receivePlayerTrack(partial, from: start, until: last.nextUp)
                        if start <= self.time && self.time < end { self.update(at: self.time) }
                    }
                    guard !Task.isCancelled, let self, self.epoch == clipID else { return }
                    self.playerContinuations[next + 1] = result.continuation
                    self.receivePlayerTrack(result.track, from: start, until: end)
                }
                guard let self else { return }
                lane.complete.insert(next)
                lane.active = nil
                lane.task = nil
                self.syncScanStatus()
                self.update(at: self.time)
            } catch {
                guard !Task.isCancelled, let self, self.epoch == clipID else { return }
                lane.issue = (isBall ? "Ball tracking: " : "Player tracking: ") + error.localizedDescription
                lane.active = nil
                lane.task = nil
                self.syncScanStatus()
            }
        }
    }

    // Each delivery replaces the same decoded interval. A cancelled chunk may be retried after a seek.
    private func receiveBallTrack(_ scan: BallScan, from start: Double, until end: Double) {
        ballRevision &+= 1
        if let request = hintRequest, request.end >= start, request.start < end {
            hintRequest = nil; completedHintRequest = nil; latestHitHint = nil
        }
        let rows = scan.observations.filter { $0.time >= start && $0.time < end }
        let range = estimates.observed(since: start, through: end.nextDown).indices
        estimates.replaceSubrange(range, with: rows)
        var starts = scan.trackStarts.filter { $0 >= start && $0 < end }
        if let first = rows.first?.time { starts.append(first) }
        trackStarts = Array(Set(trackStarts.filter { $0 < start || $0 >= end } + starts)).sorted()
        let cuts = scan.cuts.filter { $0 >= start && $0 < end }
        let savedCuts = useReviewedMarks ? clip?.playerTrack?.cuts ?? [] : []
        cutTimes = Array(Set(cutTimes.filter { $0 < start || $0 >= end } + cuts + savedCuts)).sorted()
        rebuildTimeline()
    }

    private func receivePlayerTrack(_ track: PlayerTrack, from start: Double, until end: Double) {
        let lower = poseIndex(at: start.nextDown).map { $0 + 1 } ?? 0
        let upper = poseIndex(at: end.nextDown).map { $0 + 1 } ?? 0
        let oldRows = poseRows[lower..<upper]
        let rows = track.observations.filter { $0.t >= start && $0.t < end }
        let common = zip(oldRows, rows).prefix(while: { $0 == $1 }).count
        let oldChange = oldRows.dropFirst(common).first?.t
        let newChange = rows.dropFirst(common).first?.t
        let oldCuts = poseCuts.filter { $0 >= start && $0 < end }
        let recentCuts = track.cuts.filter { $0 >= start && $0 < end }
        let cutChange = Set(oldCuts).symmetricDifference(recentCuts).min()
        if let changed = [oldChange, newChange, cutChange].compactMap({ $0 }).min() {
            if let cached = footPlacementCache, cached.at >= changed { footPlacementCache = nil }
            // A delivered prefix often just extends the previous delivery. Recompute only
            // forecasts that could have read a revised observation or scene boundary.
            if preparedPoses.keys.contains(where: { $0 >= changed }) {
                preparedPoses = preparedPoses.filter { $0.key < changed }
            }
            if let poseRequest, poseRequest.t >= changed {
                poseTask?.cancel()
                poseTask = nil
                self.poseRequest = nil
            }
        }
        poseRows.replaceSubrange(lower..<upper, with: rows)
        poseCuts = (poseCuts.filter { $0 < start || $0 >= end } + recentCuts).sorted()
        if usesRawPlayers {
            motionRows = poseRows
            playerCutTimes = poseCuts
        }
    }

    var observationsLabel: String {
        if useReviewedMarks, let track = clip?.track {
            return track.observationSource ?? "Ball marks from file"
        }
        if trackingEnabled { return "Ball tracked from video" }
        return canMarkBall ? "Manual marks" : "Ball tracking off"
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

    private func closestScoringMark(through limit: Double) -> BallObservation? {
        guard showsTimedBallTrail, let held = frozen, let targetTime else { return nil }
        let nextCut = [cutTimes, poseCuts, playerCutTimes]
            .compactMap { $0.first(where: { $0 > held.at }) }.min() ?? .infinity
        guard targetTime < nextCut else { return nil }
        let latest = min(limit, targetTime + Self.scoringTolerance, nextCut.nextDown)
        let earliest = max(held.at.nextUp, targetTime - Self.scoringTolerance)
        guard earliest <= latest else { return nil }
        // A prediction and a later detection can both be wrong. Score against human
        // observations only, even though video-only tracking continues during review.
        let manual = clip.flatMap { changedMarks[$0.id] } ?? []
        let file = useReviewedMarks ? clip?.track : nil
        let estimated = ["Ball tracked from video", "Vision estimates and manual marks"]
        let saved = file.flatMap { estimated.contains($0.observationSource ?? "") ? nil : $0.observations } ?? []
        let marks = (saved.observed(since: earliest, through: latest) + (canMarkBall ? manual : []))
            .filter { $0.time >= earliest && $0.time <= latest && $0.isVisible }
        return marks.min(by: { abs($0.time-targetTime) < abs($1.time-targetTime) })
    }

    func reviewScoringFrame() {
        guard ready, !isSeeking, showsTimedBallTrail, frozen != nil, let target = targetTime,
              target - Self.scoringTolerance <= duration else { return }
        let end = min(duration, target + Self.scoringTolerance)
        let mark = closestScoringMark(through: end)
        // Round up so a rational frame boundary cannot select the preceding image.
        let destination = CMTime(value: Int64(ceil((mark?.time ?? end) * 1e9)), timescale: 1_000_000_000)
        cancelFrameSteps()
        seekExact(destination, review: ScoringReview(destination: destination, mark: mark))
    }

    private var completedReview: ScoringReview? {
        guard let review = scoringReview, ready, frozen != nil, !isSeeking, !isPlaying,
              abs(time - review.destination.seconds) < 0.001 else { return nil }
        if review.mark != nil && pausedFrame == nil { return nil }
        return review
    }

    var displayedScoringMark: BallObservation? { completedReview?.mark }
    var reviewedWithoutMark: Bool { completedReview.map { $0.mark == nil } ?? false }

    var scoringMark: BallObservation? {
        guard ready, !isSeeking, let held = frozen, !crossesReviewCut(since: held.at) else { return nil }
        if scoringReview != nil { return displayedScoringMark }
        // Adding a lead and decoding the same movie timestamp can differ by one
        // floating-point step. The actual clock still bounds every eligible mark.
        guard let targetTime, time.nextUp >= targetTime else { return nil }
        return closestScoringMark(through: time)
    }

    var targetMark: BallObservation? { scoringMark }

    func miss(of endpoint: ForecastPoint) -> Double? {
        guard let mark = targetMark, let x = mark.x, let y = mark.y else { return nil }
        return hypot((endpoint.x-x)*size.width, (endpoint.y-y)*size.height)
    }

    var comparison: String? {
        guard let held = frozen, let mark = targetMark, let pixels = miss(of: held.point) else { return nil }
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
        if let bookmark = saved.playerPoseModel {
            do {
                let url = try LibraryState.resolve(bookmark)
                access(url)
                poseWorker = try PoseWorker(url)
            } catch { poseIssue = "Couldn’t reopen your player model. " + error.localizedDescription }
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
        racketHits.removeValue(forKey: item.id)
        manualCourts.removeValue(forKey: item.id)
        if item.id == clip?.id {
            if let first = clips.first { select(first) }
            else {
                pause()
                epoch = UUID()
                seekNumber += 1
                stillTask?.cancel()
                player.replaceCurrentItem(with: nil)
                ready = false
                cancelFrameSteps()
                frameStepper = nil
                clip = nil
                resetObservations()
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

    func importModel(playerPose: Bool = false) {
        let panel = NSOpenPanel()
        panel.title = playerPose ? "Open a RogerNet player pose model" : "Open a RogerNet ball forecast model"
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.treatsFilePackagesAsDirectories = false
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            guard ["mlpackage", "mlmodelc", "mlmodel"].contains(url.pathExtension.lowercased())
            else { throw StudioError("Choose a RogerNet .mlpackage, .mlmodel or .mlmodelc.") }
            access(url)
            if playerPose {
                let bookmark = rememberWorkspace ? try LibraryState.bookmark(url) : nil
                Task {
                    do {
                        let worker = try await Task.detached { try PoseWorker(url) }.value
                        poseTask?.cancel()
                        poseTask = nil
                        poseRequest = nil
                        preparedPoses = [:]
                        checkingPose = nil
                        poseWorker = worker
                        poseIssue = nil
                        inspectorSubject = .players
                        showInspector = true
                        figureMode = .predicted
                        setPlayerPoses(true)
                        update(at: time)
                        if let bookmark {
                            saved.playerPoseModel = bookmark
                            try saveLibrary()
                        }
                    } catch { self.error = error.localizedDescription }
                }
                return
            }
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
        guard urls.allSatisfy(StudioImport.isLocal) else {
            error = "Choose a local movie or match folder in Finder."
            return
        }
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
