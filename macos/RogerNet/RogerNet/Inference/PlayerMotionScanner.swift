// Locate the two singles players' feet in a wide end-court view on the local Mac.
import AVFoundation
import CoreGraphics
import Foundation
import Vision

struct PlayerPoint: Codable, Equatable, Sendable {
    let x: Double, y: Double
    var inFrame: Bool { (0...1).contains(x) && (0...1).contains(y) }
}

struct PlayerPair: Codable, Equatable, Sendable {
    let t: Double
    let near: PlayerPoint?, far: PlayerPoint?
}

struct PlayerTrack: Codable, Sendable {
    let schema: Int
    var observations: [PlayerPair]
    var cuts: [Double]
    var videoSHA256: String? = nil
    var observationSource: String? = nil
}

enum PlayerMotionScanner {
    private struct Candidate {
        let foot: PlayerPoint
        let height: Double
        let confidence: Double
        let court: Double
    }

    private struct Tracked {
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

    static func scan(movieURL: URL, from start: Double, duration: Double, anchors: [PlayerPair] = []) async throws -> PlayerTrack {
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
        var near = Tracked(), far = Tracked()
        var previousFingerprint: [UInt8] = []
        var fading = false
        var decodeFailure: Error?
        let marks = anchors.filter { $0.t >= start && $0.t < stop }
        let grid = stride(from: start, to: stop, by: 0.2).filter { t in
            !marks.contains { abs($0.t - t) < 0.025 }
        }
        let queries = (grid.map { (t: $0, mark: Optional<PlayerPair>.none) } +
                       marks.map { (t: $0.t, mark: Optional($0)) }).sorted { $0.t < $1.t }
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
                let people = try candidates(frame.image, nearWindow: near.searchWindow(at: t),
                                            farWindow: far.searchWindow(at: t))
                let n = near.select(people, at: t, near: true)
                let f = far.select(people.filter { $0.foot != n }, at: t, near: false)
                track.observations.append(PlayerPair(t: t, near: n, far: f))
            }
        }
        if track.observations.isEmpty, let decodeFailure { throw decodeFailure }
        return track
    }

    private static func candidates(_ image: CGImage, nearWindow: CGRect?, farWindow: CGRect?) throws -> [Candidate] {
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
        let surface = CourtSurface(image)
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
                let candidate = Candidate(foot: p, height: (top - ay) * region.height / h,
                                          confidence: Double(ankles.map(\.confidence).min()!), court: surface.score(p))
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
