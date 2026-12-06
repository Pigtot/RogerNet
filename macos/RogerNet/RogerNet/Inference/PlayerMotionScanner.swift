// Locate the two singles players and their visible body joints in a wide end-court view.
import AVFoundation
import CoreGraphics
import Foundation
import Vision

struct PlayerPoint: Codable, Equatable, Sendable {
    let x: Double, y: Double
    var inFrame: Bool { (0...1).contains(x) && (0...1).contains(y) }
}

struct PlayerPose: Codable, Equatable, Sendable {
    enum Joint: String, Codable, Sendable {
        case nose, neck, root, leftShoulder, leftElbow, leftWrist, rightShoulder, rightElbow, rightWrist
        case leftHip, leftKnee, leftAnkle, rightHip, rightKnee, rightAnkle

    }

    static let visionJoints: [(Joint, VNHumanBodyPoseObservation.JointName)] = [
        (.nose, .nose), (.neck, .neck), (.root, .root),
        (.leftShoulder, .leftShoulder), (.leftElbow, .leftElbow), (.leftWrist, .leftWrist),
        (.rightShoulder, .rightShoulder), (.rightElbow, .rightElbow), (.rightWrist, .rightWrist),
        (.leftHip, .leftHip), (.leftKnee, .leftKnee), (.leftAnkle, .leftAnkle),
        (.rightHip, .rightHip), (.rightKnee, .rightKnee), (.rightAnkle, .rightAnkle)
    ]

    static let limbs: [(Joint, Joint)] = [
        (.nose, .neck), (.neck, .root),
        (.neck, .leftShoulder), (.leftShoulder, .leftElbow), (.leftElbow, .leftWrist),
        (.neck, .rightShoulder), (.rightShoulder, .rightElbow), (.rightElbow, .rightWrist),
        (.root, .leftHip), (.leftHip, .leftKnee), (.leftKnee, .leftAnkle),
        (.root, .rightHip), (.rightHip, .rightKnee), (.rightKnee, .rightAnkle)
    ]

    let joints: [Joint: PlayerPoint]

    init?(joints: [Joint: PlayerPoint]) {
        guard joints.count >= 6, joints[.neck] != nil || joints[.root] != nil else { return nil }
        self.joints = joints
    }
}

struct PlayerPair: Codable, Equatable, Sendable {
    let t: Double
    let near: PlayerPoint?, far: PlayerPoint?
    var nearPose: PlayerPose? = nil
    var farPose: PlayerPose? = nil
}

struct PlayerTrack: Codable, Sendable {
    let schema: Int
    var observations: [PlayerPair]
    var cuts: [Double]
    var videoSHA256: String? = nil
    var observationSource: String? = nil
}

enum PlayerMotionScanner {
    fileprivate struct Candidate {
        let foot: PlayerPoint
        let height: Double
        let confidence: Double
        let court: Double
        let pose: PlayerPose?
    }

    fileprivate struct Tracked: Sendable {
        var previous: PlayerPoint?
        var last: PlayerPoint?
        var time: Double = -.infinity
        var previousTime: Double = -.infinity
        var height = 0.0

        func searchWindow(at t: Double) -> CGRect? {
            guard let last, t - time <= 0.41 else { return nil }
            let w = max(0.23, height * 1.8), h = max(0.24, height * 2.1)
            return CGRect(x: last.x - w/2, y: last.y - height/2 - h/2, width: w, height: h)
        }

        mutating func select(_ people: [Candidate], at t: Double, near: Bool) -> PlayerPoint? {
            var best: Candidate?
            var low = Double.infinity
            let active = last != nil && t - time < 0.85
            for p in people {
                let foot = p.foot
                // Wide end-court shot. On first detection avoid the sidelines and spectators.
                let yr: ClosedRange<Double> = near ? 0.52...0.99 : 0.08...0.54
                let hr: ClosedRange<Double> = near ? 0.075...0.54 : 0.027...0.22
                guard yr.contains(foot.y), hr.contains(p.height) else { continue }
                let score: Double
                if active, let anchor = last {
                    let dt = t - time
                    var expected = anchor
                    if let previous, time > previousTime {
                        let fraction = min(1, dt / (time - previousTime))
                        expected = PlayerPoint(x: anchor.x + (anchor.x - previous.x) * fraction,
                                               y: anchor.y + (anchor.y - previous.y) * fraction)
                    }
                    let dx = foot.x - expected.x, dy = foot.y - expected.y
                    guard hypot(foot.x - anchor.x, (foot.y - anchor.y) * 1.5) < 0.055 + dt * (near ? 0.65 : 0.38) else { continue }
                    score = dx * dx + 2 * dy * dy + 0.12 * pow(p.height - height, 2)
                } else {
                    guard (0.08...0.94).contains(foot.x), p.court >= (near ? 0.60 : 0.70) else { continue }
                    let dx = foot.x - 0.5, dy = foot.y - (near ? 0.82 : 0.34)
                    score = dx * dx * 0.30 + dy * dy * 1.2 + 0.08 * pow(p.height - (near ? 0.20 : 0.09), 2)
                }
                // Match image evidence before the first identity lock. Officials and
                // spectators often have bleachers, a wall or a chair beside their feet.
                let appearance = pow(1 - p.court, 2) * 0.48 + (1 - p.confidence) * 0.025
                let cost = score + (active ? appearance * 0.035 : appearance)
                if cost < low { low = cost; best = p }
            }
            guard let best else { return nil }
            previous = active ? last : nil
            previousTime = time
            last = best.foot
            height = best.height
            time = t
            return best.foot
        }
    }

    struct Continuation: Sendable {
        fileprivate let movie: URL
        fileprivate let end: Double
        fileprivate let near, far: Tracked
        fileprivate let fingerprint: [UInt8]
        fileprivate let fading: Bool
        fileprivate let farCourt: ClosedRange<Double>?
        fileprivate let geometryTime, farResumeTime: Double
    }

    typealias Progress = @MainActor @Sendable (PlayerTrack) -> Void

    static func scanChunk(movieURL: URL, from start: Double, until end: Double, continuing prior: Continuation?,
                          progress: Progress? = nil)
        async throws -> (track: PlayerTrack, continuation: Continuation) {
        guard start.isFinite, start >= 0, end.isFinite, end > start else { throw BallScanError.cannotRead }
        // A seek or a different movie starts fresh. An adjacent scan carries association
        // from earlier pixels and compares the new frame to the last frame for camera cuts.
        let sameSegment = prior?.movie == movieURL.standardizedFileURL && prior?.end == start
        let warmup = max(0, start - 1)
        guard sameSegment, let prior else {
            return try await scanFrames(movieURL: movieURL, from: warmup, duration: end-warmup, anchors: [], prior: nil, progress: progress)
        }
        // A nearby sideline official can satisfy pose and motion constraints indefinitely.
        // Recheck the far player's identity from the adjacent, already observed overlap.
        let overlap = try await scanFrames(movieURL: movieURL, from: warmup, duration: start - warmup, anchors: [], prior: nil)
        let independent = overlap.continuation.far
        let previous = prior.far
        let agrees: Bool
        if let a = independent.last, let b = previous.last,
           start - independent.time <= 0.41, start - previous.time <= 0.41 {
            let dt = abs(independent.time - previous.time)
            agrees = hypot(a.x-b.x, (a.y-b.y)*1.5) < 0.055 + dt*0.38
        } else { agrees = false }
        let continuity = Continuation(movie: prior.movie, end: prior.end, near: prior.near,
                                      far: agrees ? previous : independent, fingerprint: prior.fingerprint,
                                      fading: prior.fading, farCourt: overlap.continuation.farCourt,
                                      geometryTime: overlap.continuation.geometryTime,
                                      farResumeTime: agrees || previous.last == nil ? prior.farResumeTime : start + 0.7)
        return try await scanFrames(movieURL: movieURL, from: start, duration: end-start, anchors: [], prior: continuity, progress: progress)
    }

    static func scan(movieURL: URL, from start: Double, duration: Double, anchors: [PlayerPair] = []) async throws -> PlayerTrack {
        try await scanFrames(movieURL: movieURL, from: start, duration: duration, anchors: anchors, prior: nil).track
    }

    // Run Vision on the paused target image so a fast-moving wrist isn't compared with
    // a pose sampled 200 ms earlier. This measurement never enters the forecast history.
    static func targetFrame(_ image: CGImage, at stamp: Double, prior: PlayerPair?) async throws -> PlayerPair {
        try Task.checkCancellation()
        if let prior, abs(prior.t - stamp) < 0.00001 { return prior }
        let recent = prior.flatMap { (0...0.22).contains(stamp - $0.t) ? $0 : nil }
        func track(_ foot: PlayerPoint?, _ pose: PlayerPose?) -> Tracked {
            guard let foot, let top = pose?.joints.values.map(\.y).min(), let recent else { return Tracked() }
            return Tracked(last: foot, time: recent.t, height: max(0.025, foot.y - top))
        }
        var near = track(recent?.near, recent?.nearPose), far = track(recent?.far, recent?.farPose)
        let surface = CourtSurface(image)
        let people = try candidates(image, surface: surface, nearWindow: near.searchWindow(at: stamp),
                                    farWindow: far.searchWindow(at: stamp))
        let n = near.select(people, at: stamp, near: true)
        let width = far.last == nil ? surface.farPlayingWidth() : nil
        let eligible = people.filter { $0.foot != n && (width?.contains($0.foot.x) ?? true) }
        let f = far.select(far.last == nil ? eligible.map(surface.farAcquisition) : eligible,
                           at: stamp, near: false)
        return PlayerPair(t: stamp, near: n, far: f,
                          nearPose: n.flatMap { foot in people.first { $0.foot == foot }?.pose },
                          farPose: f.flatMap { foot in people.first { $0.foot == foot }?.pose })
    }

    private static func scanFrames(movieURL: URL, from start: Double, duration: Double,
                                   anchors: [PlayerPair], prior: Continuation?, progress: Progress? = nil)
        async throws -> (track: PlayerTrack, continuation: Continuation) {
        guard start.isFinite, start >= 0, duration.isFinite, duration > 0 else { throw BallScanError.cannotRead }
        let asset = AVURLAsset(url: movieURL)
        let total = try await asset.load(.duration).seconds
        let stop = min(start + duration, total)
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: 1920, height: 1920)
        // Never inspect later images to report an earlier observation. Record the image's
        // true presentation timestamp; the seek grid is only a convenient sampling device.
        generator.requestedTimeToleranceAfter = .zero
        var track = PlayerTrack(schema: 1, observations: [], cuts: [])
        var near = prior?.near ?? Tracked(), far = prior?.far ?? Tracked()
        var previousFingerprint = prior?.fingerprint ?? []
        var fading = prior?.fading ?? false
        var farCourt = prior?.farCourt
        var geometryTime = prior?.geometryTime ?? -.infinity
        var farResumeTime = prior?.farResumeTime ?? -.infinity
        var decodeFailure: Error?
        let marks = anchors.filter { $0.t >= start && $0.t < stop }
        let grid = stride(from: start, to: stop, by: 0.2).filter { t in
            !marks.contains { abs($0.t - t) < 0.025 }
        }
        let queries = (grid.map { (t: $0, mark: Optional<PlayerPair>.none) } +
                       marks.map { (t: $0.t, mark: Optional($0)) }).sorted { $0.t < $1.t }
        var lastDelivery = start - 0.6
        for (query, review) in queries {
            try Task.checkCancellation()
            generator.requestedTimeToleranceBefore = review == nil ? CMTime(seconds: 0.12, preferredTimescale: 60000) : .zero
            let frame: (image: CGImage, actualTime: CMTime)
            do {
                frame = try await generator.image(at: CMTime(seconds: query, preferredTimescale: 1_000_000))
            } catch {
                try Task.checkCancellation()
                // Edited movies can have an empty first presentation interval. Resume
                // at the next real timestamp instead of fabricating a position there.
                decodeFailure = error
                continue
            }
            let stamp = frame.actualTime.seconds
            if review != nil && abs(stamp - query) > 0.00002 { continue }
            let t = review == nil ? stamp : max(query, stamp)
            guard t >= start, t < stop, t <= query + 0.00001,
                  t > (track.observations.last?.t ?? -.infinity) else { continue }
            try autoreleasepool {
                let fingerprint = sceneFingerprint(frame.image)
                let dark = fingerprint.reduce(0) { $0 + Int($1) } < fingerprint.count * 30
                if dark {
                    if !fading { track.cuts.append(t) }
                    fading = true
                    near = Tracked()
                    far = Tracked()
                    farCourt = nil; geometryTime = -.infinity; farResumeTime = -.infinity
                    previousFingerprint = []
                    track.observations.append(PlayerPair(t: t, near: nil, far: nil))
                    return
                }
                fading = false
                if fingerprint.count > 0, fingerprint.count == previousFingerprint.count {
                    let total = zip(fingerprint, previousFingerprint).reduce(0) { $0 + abs(Int($1.0) - Int($1.1)) }
                    if total > fingerprint.count * 45 {
                        track.cuts.append(t)
                        near = Tracked()
                        far = Tracked()
                        farCourt = nil; geometryTime = -.infinity; farResumeTime = -.infinity
                    }
                }
                previousFingerprint = fingerprint
                // An optional reviewed mark reidentifies the correct athlete at this
                // image time. Later anchors never influence earlier estimates.
                if let mark = review {
                    near = Tracked(last: mark.near, time: t, height: 0.17)
                    far = Tracked(last: mark.far, time: t, height: 0.08)
                    track.observations.append(PlayerPair(t: t, near: mark.near, far: mark.far))
                    return
                }
                let surface = CourtSurface(frame.image)
                // Estimate the court in the camera coordinates. On an oblique view its
                // playing area can sit well to the left or right of the image centre.
                if t - geometryTime >= 0.8 || farCourt == nil && far.last == nil {
                    farCourt = surface.farPlayingWidth()
                    geometryTime = t
                }
                if let court = farCourt, let last = far.last, far.previous == nil, !court.contains(last.x) {
                    far = Tracked()
                    // Separate identities by more than the forecaster's 0.7 s velocity
                    // window; an official's old foot must never become part of a rally player's run.
                    farResumeTime = t + 0.7
                }
                let people = try candidates(frame.image, surface: surface, nearWindow: near.searchWindow(at: t),
                                            farWindow: far.searchWindow(at: t))
                let n = near.select(people, at: t, near: true)
                let acquired = far.last != nil && t - far.time < 0.85
                let eligible = people.filter { p in p.foot != n && (acquired || (farCourt?.contains(p.foot.x) ?? true)) }
                let accepted = far.select(acquired ? eligible : eligible.map(surface.farAcquisition), at: t, near: false)
                let f = t >= farResumeTime ? accepted : nil
                let nearPose = n.flatMap { foot in people.first { $0.foot == foot }?.pose }
                let farPose = f.flatMap { foot in people.first { $0.foot == foot }?.pose }
                track.observations.append(PlayerPair(t: t, near: n, far: f, nearPose: nearPose, farPose: farPose))
            }
            // Let playback use the samples already observed while Vision scans ahead in this chunk.
            if let progress, t - lastDelivery >= 0.59 {
                try Task.checkCancellation()
                await progress(track)
                lastDelivery = t
            }
        }
        if track.observations.isEmpty, let decodeFailure { throw decodeFailure }
        return (track, Continuation(movie: movieURL.standardizedFileURL, end: stop, near: near, far: far,
                                    fingerprint: previousFingerprint, fading: fading, farCourt: farCourt,
                                    geometryTime: geometryTime, farResumeTime: farResumeTime))
    }

    private static func candidates(_ image: CGImage, surface: CourtSurface, nearWindow: CGRect?, farWindow: CGRect?) throws -> [Candidate] {
        let w = CGFloat(image.width), h = CGFloat(image.height)
        // Pose detection internally downsamples its input. Magnify the far half in
        // overlapping tiles so a 45-pixel-tall player survives that downsampling.
        var windows: [CGRect] = []
        if let nearWindow { windows.append(nearWindow) }
        else {
            for x in [0.0, 0.26, 0.52] {
                windows.append(CGRect(x: x, y: 0.36, width: 0.48, height: 0.64))
            }
        }
        if let farWindow { windows.append(farWindow) }
        else {
            for x in [0.0, 0.18, 0.36, 0.54, 0.72] {
                for y in [0.0, 0.24] {
                    windows.append(CGRect(x: x, y: y, width: 0.28, height: 0.31))
                }
            }
        }
        var people: [Candidate] = []
        for window in windows {
            let region = window.applying(CGAffineTransform(scaleX: w, y: h)).integral
                .intersection(CGRect(x: 0, y: 0, width: w, height: h))
            guard let crop = image.cropping(to: region) else { continue }
            let request = VNDetectHumanBodyPoseRequest()
            try VNImageRequestHandler(cgImage: crop).perform([request])
            for person in request.results ?? [] {
                let joints = try person.recognizedPoints(.all)
                let ankles = [joints[.leftAnkle], joints[.rightAnkle]].compactMap { $0 }.filter { $0.confidence >= 0.2 }
                let heads = [joints[.nose], joints[.neck], joints[.leftShoulder], joints[.rightShoulder]].compactMap { $0 }.filter { $0.confidence >= 0.2 }
                guard !ankles.isEmpty, let top = heads.map(\.location.y).max() else { continue }
                let ax = ankles.map(\.location.x).reduce(0, +) / Double(ankles.count)
                let ay = ankles.map(\.location.y).reduce(0, +) / Double(ankles.count)
                let p = PlayerPoint(x: (region.minX + region.width * ax) / w, y: (region.minY + region.height * (1-ay)) / h)
                guard p.inFrame else { continue }
                var poseJoints: [PlayerPose.Joint: PlayerPoint] = [:]
                for (joint, vision) in PlayerPose.visionJoints {
                    guard let mark = joints[vision], mark.confidence >= 0.27 else { continue }
                    let point = PlayerPoint(x: (region.minX + region.width * mark.location.x) / w,
                                            y: (region.minY + region.height * (1 - mark.location.y)) / h)
                    if point.inFrame { poseJoints[joint] = point }
                }
                let candidate = Candidate(foot: p, height: (top - ay) * region.height / h,
                                          confidence: Double(ankles.map(\.confidence).min()!), court: surface.score(p),
                                          pose: PlayerPose(joints: poseJoints))
                if let same = people.firstIndex(where: { hypot($0.foot.x - p.x, $0.foot.y - p.y) < 0.017 }) {
                    if candidate.confidence > people[same].confidence { people[same] = candidate }
                } else { people.append(candidate) }
            }
        }
        return people
    }

    private static func sceneFingerprint(_ image: CGImage) -> [UInt8] {
        var pixels = [UInt8](repeating: 0, count: 24 * 16)
        pixels.withUnsafeMutableBytes { ptr in
            if let ctx = CGContext(data: ptr.baseAddress, width: 24, height: 16, bitsPerComponent: 8,
                                   bytesPerRow: 24, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0) {
                ctx.draw(image, in: CGRect(x: 0, y: 0, width: 24, height: 16))
            }
        }
        return pixels
    }
}

/// Learn the dominant playing-surface colors from the middle of this frame. The
/// palette changes on clay, grass and hard courts; no predefined court color is assumed.
private struct CourtSurface {
    let w = 200, h = 112
    let pixels: [UInt8]
    let palette: [[Int]]

    init(_ image: CGImage) {
        let w = self.w, h = self.h
        var data = [UInt8](repeating: 0, count: w * h * 4)
        data.withUnsafeMutableBytes { bytes in
            if let context = CGContext(data: bytes.baseAddress, width: w, height: h, bitsPerComponent: 8,
                                       bytesPerRow: w * 4, space: CGColorSpaceCreateDeviceRGB(),
                                       bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) {
                context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            }
        }
        pixels = data
        var count: [Int: Int] = [:]
        for y in stride(from: h * 47 / 100, to: h * 78 / 100, by: 2) {
            for x in stride(from: w * 3 / 10, to: w * 65 / 100, by: 2) {
                let i = 4 * (y * w + x)
                let a = (Int(data[i]) + 10) / 20
                let b = (Int(data[i + 1]) + 10) / 20
                let c = (Int(data[i + 2]) + 10) / 20
                count[(a << 8) | (b << 4) | c, default: 0] += 1
            }
        }
        palette = count.sorted { lhs, rhs in lhs.value == rhs.value ? lhs.key < rhs.key : lhs.value > rhs.value }
            .prefix(5).map { item in [item.key >> 8, (item.key >> 4) & 15, item.key & 15].map { $0 * 20 } }
    }

    func score(_ point: PlayerPoint) -> Double {
        let cx = min(w-1, Int(point.x * Double(w))), cy = min(h-1, Int(point.y * Double(h)))
        var onCourt = 0, n = 0
        for y in max(0, cy-3)...min(h-1, cy+2) {
            for x in max(0, cx-5)...min(w-1, cx+5) {
                let i = 4 * (y*w+x)
                if palette.contains(where: { color in
                    abs(Int(pixels[i])-color[0]) < 43 && abs(Int(pixels[i+1])-color[1]) < 43 && abs(Int(pixels[i+2])-color[2]) < 43
                }) { onCourt += 1 }
                n += 1
            }
        }
        return Double(onCourt) / Double(max(1, n))
    }
}

private extension CourtSurface {
    struct Stripe {
        let left, right, y: Int
        let slope, strength: Double
        var width: Int { right - left + 1 }
    }

    // Two long, nearly parallel pale markings on a uniform playing surface give
    // conservative lateral bounds. They need not be classified as specific court lines.
    func farPlayingWidth() -> ClosedRange<Double>? {
        let luminance = stride(from: 0, to: pixels.count, by: 4).map {
            (Int(pixels[$0]) + Int(pixels[$0+1]) + Int(pixels[$0+2])) / 3
        }
        var ridge = [Bool](repeating: false, count: w*h)
        for y in 3..<(h-3) {
            for x in 0..<w {
                let i = y*w+x
                if luminance[i] > 105 && luminance[i] - max(luminance[i-3*w],luminance[i+3*w]) > 10 {
                    ridge[i-w] = true; ridge[i] = true; ridge[i+w] = true
                }
            }
        }
        var stripes: [Stripe] = []
        for tilt in -10...10 {
            let slope = Double(tilt) / 50
            let offset = (0..<w).map { Int((Double($0-w/2)*slope).rounded()) }
            for y in (h*12/100)..<(h*58/100) {
                var left = 0, last = -8, count = 0
                func append() {
                    let span = last-left+1
                    guard count*100 >= w*23, span*100 <= w*88, count*100 >= span*82 else { return }
                    // A line on court has a relatively uniform strip below it. White
                    // spectators and lettering usually sit above a textured background.
                    var colors = [[Int](),[Int](),[Int]()]
                    for x in stride(from: left, through: last, by: 4) {
                        let i = (max(0,min(h-1,y+offset[x]+4))*w+x)*4
                        for c in 0..<3 { colors[c].append(Int(pixels[i+c])) }
                    }
                    let med = colors.map { $0.sorted()[$0.count/2] }
                    guard med.max()! - med.min()! > 13 else { return }
                    let uniform = colors[0].indices.filter { i in
                        (0..<3).allSatisfy { abs(colors[$0][i]-med[$0]) <= 28 }
                    }.count
                    guard uniform*4 >= colors[0].count*3 else { return }
                    stripes.append(Stripe(left:left,right:last,y:y,slope:slope,strength:Double(count)/Double(w)))
                }
                for x in 0..<w where ridge[max(0,min(h-1,y+offset[x]))*w+x] {
                    if x-last > 5 { append(); left=x; count=0 }
                    last=x; count += 1
                }
                append()
            }
        }
        var unique: [Stripe] = []
        for stripe in stripes.sorted(by: { $0.strength > $1.strength }) {
            if !unique.contains(where: { abs($0.y-stripe.y)<4 && abs($0.left-stripe.left)<w*15/100 &&
                                         abs($0.right-stripe.right)<w*15/100 }) { unique.append(stripe) }
        }
        var best = 0.0, bounds: ClosedRange<Double>?
        for a in unique {
            for b in unique {
                let separation = Double(b.y-a.y)/Double(h), ratio = Double(b.width)/Double(a.width)
                guard (0.045...0.26).contains(separation), (0.68...1.30).contains(ratio),
                      Double(abs(a.left+a.right-b.left-b.right)) < 0.45*Double(a.width),
                      abs(a.slope-b.slope)<0.12 else { continue }
                let score = (min(a.strength,b.strength)+0.15*(a.strength+b.strength))*(1.2-Double(a.y)/Double(h))
                if score > best {
                    best = score
                    // A legitimate wide return can carry the player beyond the doubles alley.
                    let margin = 0.16*Double(max(a.width,b.width))
                    bounds = ((Double(min(a.left,b.left))-margin)/Double(w))...((Double(max(a.right,b.right))+margin)/Double(w))
                }
            }
        }
        return bounds
    }
}

private extension CourtSurface {
    // The apron behind a blue hard court may be green. A real player standing there has
    // low agreement with the interior palette. Verify that the blue court is immediately
    // ahead of their feet; a nearby official can stand on the same green apron outside it.
    func farAcquisition(_ person: PlayerMotionScanner.Candidate) -> PlayerMotionScanner.Candidate {
        guard let pose = person.pose, let top = pose.joints[.neck] ?? pose.joints[.nose],
              person.foot.y - top.y > 0.025, person.height < 0.15,
              person.foot.y < 0.54, person.foot.y > 0.1 else { return person }
        let x = Int(person.foot.x * Double(w)), y = Int(person.foot.y * Double(h))
        guard x >= 7, x < w - 7, y > 1, y + 14 < h else { return person }
        func count(_ xs: ClosedRange<Int>, _ ys: ClosedRange<Int>, blue: Bool) -> Int {
            var hits = 0
            for j in ys { for i in xs {
                let k = (j*w+i)*4
                let r = Int(pixels[k]), g = Int(pixels[k+1]), b = Int(pixels[k+2])
                if blue ? (b > 65 && b-g >= 9 && b-r >= 4 && abs(r-g) <= 35) :
                          (g > 70 && g-r >= 10 && g-b >= 16) { hits += 1 }
            } }
            return hits
        }
        // An official against the dark back wall can have green signage at their ankles
        // and a brightly lit apron below. Require the ankle to sit on that apron itself.
        func flankGreen(_ j: Int) -> Int {
            let samples = [-6,-5,-4,-3,-2,2,3,4,5,6].map { i in Int(pixels[(j*w+x+i)*4+1]) }.sorted()
            return (samples[4]+samples[5])/2
        }
        let floor = (y...y+5).map(flankGreen).max() ?? 0
        guard flankGreen(y)*100 >= 86*floor else { return person }
        let span = (x-6)...(x+6)
        guard count(span,(y-1)...(y+2),blue:false) >= 24,
              count(span,(y+5)...(y+12),blue:true) >= 52,
              count((x-3)...(x+3),(y+8)...(y+14),blue:true) >= 25 else { return person }
        return .init(foot:person.foot, height:person.height, confidence:person.confidence,
                     court:max(0.96,person.court), pose:pose)
    }
}
