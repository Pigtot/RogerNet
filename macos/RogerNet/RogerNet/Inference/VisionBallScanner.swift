// Find moving tennis-ball candidates from current and earlier decoded movie frames on this Mac.
import AVFoundation
import Foundation
import simd

struct BallScan: Sendable {
    var observations: [BallObservation] = []
    var cuts: [Double] = []
    var trackStarts: [Double] = []
}

typealias BallScanProgress = @Sendable (_ prefix: BallScan, _ decodedThrough: Double) async -> Void

// Advance on real decoded frame timestamps, including frames with no ball.
// Deliver the final partial interval when a read ends between the 200 ms updates.
struct BallScanCadence {
    private var published: Double?
    private var decoded: Double?

    mutating func reached(_ time: Double) -> Bool {
        guard time.isFinite, time > (decoded ?? -.infinity) else { return false }
        decoded = time
        if let published, time - published < 0.2 - 1e-9 { return false }
        published = time
        return true
    }

    var unpublishedEnd: Double? { decoded != published ? decoded : nil }
}

enum BallScanError: LocalizedError {
    case noVideo, cannotRead

    var errorDescription: String? {
        switch self {
        case .noVideo: return "The movie has no readable video track."
        case .cannotRead: return "The video decoder could not read this part of the movie."
        }
    }
}

enum VisionBallScanner {
    /// Start a fresh track at each seek. A position can only be emitted on a real decoded frame.
    static func scan(movieURL: URL, from start: Double, duration: Double,
                     appearanceModel: BallAppearanceRanker? = BallAppearanceRanker.bundled,
                     progress: BallScanProgress? = nil) async throws -> BallScan {
        guard start.isFinite, start >= 0, duration.isFinite, duration > 0 else { throw BallScanError.cannotRead }
        let asset = AVURLAsset(url: movieURL)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw BallScanError.noVideo }
        let transform = try await track.load(.preferredTransform)
        let size = try await track.load(.naturalSize)
        let appearanceModel = BallAppearanceRanker.supports(width: size.width, height: size.height)
            ? appearanceModel : nil
        let frame = CGRect(origin: .zero, size: size).applying(transform).standardized
        guard frame.width > 0, frame.height > 0 else { throw BallScanError.noVideo }
        let reader = try AVAssetReader(asset: asset)
        reader.timeRange = CMTimeRange(start: CMTime(seconds: start, preferredTimescale: 60000),
                                       duration: CMTime(seconds: duration, preferredTimescale: 60000))
        // Native luma and subsampled chroma avoid a full-resolution RGB conversion.
        let output = AVAssetReaderTrackOutput(track: track, outputSettings:
            [String(kCVPixelBufferPixelFormatTypeKey): kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange])
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { throw BallScanError.cannotRead }
        reader.add(output)
        guard reader.startReading() else { throw reader.error ?? BallScanError.cannotRead }
        defer { reader.cancelReading() }

        var result = BallScan()
        var previous: CVPixelBuffer?
        var background: [(t: Double, image: CVPixelBuffer)] = []
        var tracker = BallTracker()
        var learned = RankedBallTracks()
        var cadence = BallScanCadence()
        while let sample = output.copyNextSampleBuffer() {
            try Task.checkCancellation()
            let t = CMSampleBufferGetPresentationTimeStamp(sample).seconds
            guard t >= start, t < start + duration, let buffer = CMSampleBufferGetImageBuffer(sample) else { continue }
            try autoreleasepool {
                defer {
                    previous = buffer
                    if appearanceModel != nil {
                        background.append((t,buffer))
                        while background.count > 1 && background[1].t < t-0.10 { background.removeFirst() }
                    }
                }
                guard let previous else { return }
                guard let current = LumaFrame(buffer), let prior = LumaFrame(previous) else {
                    throw BallScanError.cannotRead
                }
                if current.isCut(from: prior) {
                    result.cuts.append(t)
                    tracker = BallTracker()
                    background.removeAll()
                    learned = RankedBallTracks()
                    return
                }
                let p: SIMD2<Double>
                let starts: Bool
                if let appearanceModel {
                    guard let image = BallImage(buffer), let previousImage = BallImage(previous),
                          let earlier = BallImage(background.first?.image ?? previous),
                          let fix = learned.observe(image.proposals(previous: previousImage, older: earlier, ranker: appearanceModel), model: appearanceModel,
                                                    at: t, width: image.width, height: image.height) else { return }
                    (p, starts) = (fix.xy, fix.starts)
                } else {
                    guard let fix = tracker.observe(current.candidates(previous: prior), at: t) else { return }
                    (p, starts) = (fix.point, fix.startsTrack)
                }
                let displayed = CGPoint(x: p.x * size.width, y: p.y * size.height).applying(transform)
                let row = BallObservation(time: t, x: (displayed.x - frame.minX) / frame.width,
                                          y: (displayed.y - frame.minY) / frame.height)
                if row.isVisible {
                    if starts { result.trackStarts.append(t) }
                    result.observations.append(row)
                }
            }
            if let progress, cadence.reached(t) { await progress(result, t) }
        }
        if reader.status == .failed { throw reader.error ?? BallScanError.cannotRead }
        try Task.checkCancellation()
        if let progress, let last = cadence.unpublishedEnd { await progress(result, last) }
        return result
    }
}

private struct BallCandidate {
    // Positions and motion distances are expressed on a 1080-line version of this image.
    let xy: SIMD2<Double>
    let unit: SIMD2<Double>
    let quality: Double
}

private final class LumaFrame {
    private let buffer: CVPixelBuffer
    private let luma, chroma: UnsafePointer<UInt8>
    private let width, height, pitch, chromaPitch: Int

    init?(_ buffer: CVPixelBuffer) {
        guard CVPixelBufferGetPlaneCount(buffer) == 2,
              CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return nil }
        guard let y = CVPixelBufferGetBaseAddressOfPlane(buffer, 0),
              let uv = CVPixelBufferGetBaseAddressOfPlane(buffer, 1) else {
            CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
            return nil
        }
        self.buffer = buffer
        luma = UnsafeRawPointer(y).assumingMemoryBound(to: UInt8.self)
        chroma = UnsafeRawPointer(uv).assumingMemoryBound(to: UInt8.self)
        pitch = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        chromaPitch = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
        width = CVPixelBufferGetWidthOfPlane(buffer, 0)
        height = CVPixelBufferGetHeightOfPlane(buffer, 0)
    }

    deinit { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }

    func isCut(from previous: LumaFrame) -> Bool {
        guard width == previous.width, height == previous.height else { return true }
        var total = 0, changed = 0, n = 0
        for y in stride(from: 0, to: height, by: max(1, height / 18)) {
            for x in stride(from: 0, to: width, by: max(1, width / 28)) {
                let brightness = abs(Int(luma[y*pitch+x]) - Int(previous.luma[y*previous.pitch+x]))
                let uv = (y / 2) * chromaPitch + 2 * (x / 2)
                let other = (y / 2) * previous.chromaPitch + 2 * (x / 2)
                let color = abs(Int(chroma[uv]) - Int(previous.chroma[other])) +
                    abs(Int(chroma[uv+1]) - Int(previous.chroma[other+1]))
                let difference = brightness + color / 2
                total += difference
                if difference > 23 { changed += 1 }
                n += 1
            }
        }
        return total > n * 43 || (total > n * 30 && changed * 10 > n * 6)
    }

    private func courtChroma() -> (Int, Int) {
        // Estimate the playing surface from the current central image. Both clay and
        // hard courts can be uniform; the camera's dominant hue supplies a soft prior.
        var cb = [Int](), cr = [Int]()
        for y in stride(from: height * 2 / 5, to: height * 4 / 5, by: max(1, height / 24)) {
            for x in stride(from: width / 4, to: width * 3 / 4, by: max(1, width / 32)) {
                let i = y / 2 * chromaPitch + (x / 2) * 2
                cb.append(Int(chroma[i])); cr.append(Int(chroma[i+1]))
            }
        }
        if cb.isEmpty { return (128,128) }
        cb.sort(); cr.sort()
        return (cb[cb.count/2], cr[cr.count/2])
    }

    func candidates(previous: LumaFrame) -> [BallCandidate] {
        let step = max(1, Int((Double(height) / 540).rounded()))
        let r = max(4, 4 * step), diag = max(3, (r * 3) / 4)
        let outer = 3 * r
        guard width > 2 * outer, height > 2 * outer else { return [] }
        let court = courtChroma()
        let scale = 1080 / Double(height)
        var candidates: [BallCandidate] = []
        let ring = [-r*pitch, -diag*pitch+diag, r, diag*pitch+diag, r*pitch, diag*pitch-diag, -r, -diag*pitch-diag]
        // Motion on a ball should be compact. Shoes, bright parts of a racket, and jersey
        // edges usually move together with many surrounding pixels on one side.
        var neighborhood: [(dx: Int, dy: Int)] = []
        for dy in stride(from: -outer, through: outer, by: 2 * step) {
            for dx in stride(from: -outer, through: outer, by: 2 * step)
            where max(abs(dx),abs(dy)) > r { neighborhood.append((dx,dy)) }
        }
        for y in stride(from: outer, to: height - outer, by: step) {
            let row = y * pitch, old = y * previous.pitch
            for x in stride(from: outer, to: width - outer, by: step) {
                let i = row + x
                let peak = Int(luma[i])
                guard peak >= 94, peak - Int(previous.luma[old+x]) >= 18 else { continue }
                // Sparse local maxima greatly reduce work on court lines and flat jerseys.
                guard luma[i] >= luma[i-step], luma[i] >= luma[i+step], luma[i] >= luma[i-step*pitch],
                      luma[i] >= luma[i+step*pitch] else { continue }
                var surround = ring.map { Int(luma[i+$0]) }
                surround.sort()
                let bg = (surround[3]+surround[4])/2
                let contrast = peak-bg
                guard contrast >= 28, peak - surround[5] >= 14 else { continue }
                let change = peak - max(Int(previous.luma[old+x]), Int(previous.luma[old+x-step]),
                                        Int(previous.luma[old+x+step]), Int(previous.luma[old+x-step*previous.pitch]),
                                        Int(previous.luma[old+x+step*previous.pitch]))
                guard change >= 8 else { continue }

                // Measure shape and centroid inside the bright component. A long painted
                // line and a large sleeve generally extend to the edge in multiple places.
                let threshold = bg + max(15, contrast / 2)
                var n = 0, border = 0, sumX = 0, sumY = 0
                var left = r, right = -r, top = r, bottom = -r
                for dy in stride(from: -r, through: r, by: step) {
                    for dx in stride(from: -r, through: r, by: step) where Int(luma[i+dy*pitch+dx]) >= threshold {
                        n += 1
                        sumX += dx; sumY += dy
                        left = min(left, dx); right = max(right, dx)
                        top = min(top, dy); bottom = max(bottom, dy)
                        if abs(dx) == r || abs(dy) == r { border += 1 }
                    }
                }
                guard n >= 2, n <= 42, border <= 7 else { continue }
                let shape = Double(min(right-left, bottom-top) + step) / Double(max(right-left, bottom-top) + step)
                guard shape >= 0.23 else { continue }
                let centerX = Double(x) + Double(sumX) / Double(n)
                let centerY = Double(y) + Double(sumY) / Double(n)
                let uv = (y/2)*chromaPitch + ((x+outer)/2)*2
                let uv2 = (y/2)*chromaPitch + ((x-outer)/2)*2
                let cb = (Int(chroma[uv]) + Int(chroma[uv2]))/2
                let cr = (Int(chroma[uv+1]) + Int(chroma[uv2+1]))/2
                let colorDistance = hypot(Double(cb-court.0), Double(cr-court.1))
                let contrastScore = min(1.2, Double(contrast)/95)
                let motionScore = min(1, Double(change)/78)
                let texturePenalty = min(1, Double(surround[6]-surround[1])/67)
                let baseQuality = 1.1*contrastScore + 0.85*motionScore + 0.6*shape +
                    1.3*(1-min(1,colorDistance/27)) - 0.75*texturePenalty - 0.09*Double(border)
                guard baseQuality >= 1.85 else { continue }
                var moving = 0, textured = 0
                for offset in neighborhood {
                    let current = Int(luma[i + offset.dy*pitch + offset.dx])
                    let prior = Int(previous.luma[old+x + offset.dy*previous.pitch + offset.dx])
                    if abs(current-prior) > 16 { moving += 1 }
                    if abs(current-bg) > 23 { textured += 1 }
                }
                let count = Double(neighborhood.count)
                var busyQuadrants = [0, 0, 0, 0]
                // A court line can pass next to the ball. A moving athlete, by contrast,
                // generally occupies a large contiguous area in at least one quadrant.
                let spread = 6 * r
                for dy in stride(from: -spread, through: spread, by: r) {
                    let sy = min(height-1, max(0,y+dy))
                    for dx in stride(from: -spread, through: spread, by: r) {
                        let sx = min(width-1, max(0,x+dx))
                        let oldValue = Int(previous.luma[sy*previous.pitch+sx])
                        if abs(Int(luma[sy*pitch+sx])-oldValue) > 18 {
                            busyQuadrants[(dy >= 0 ? 2 : 0) + (dx >= 0 ? 1 : 0)] += 1
                        }
                    }
                }
                let movingBody = max(0, Double(busyQuadrants.max()! - 3) / 36)
                let quality = baseQuality - min(2.4, Double(moving)/count * 5.5)
                    - min(0.9, Double(textured)/count * 1.65) - min(2.0, 6.5*movingBody)
                guard quality >= 0.95 else { continue }
                candidates.append(BallCandidate(xy: SIMD2(centerX,centerY)*scale,
                                                unit: SIMD2(centerX/Double(width),centerY/Double(height)),
                                                quality: quality))
            }
        }
        candidates.sort { $0.quality > $1.quality }
        var kept: [BallCandidate] = []
        for candidate in candidates {
            if !kept.contains(where: { simd_length_squared($0.xy - candidate.xy) < 49 }) {
                kept.append(candidate)
                if kept.count == 36 { break }
            }
        }
        return kept
    }
}

private struct BallTracker {
    private struct Track {
        let id: Int
        let point: BallCandidate
        let velocity: SIMD2<Double>
        let evidence: Double
        let count: Int
        let time: Double
        let recentDistance: Double
    }
    private var tracks: [Track] = []
    private var nextID = 0
    private var lastWinnerID: Int?
    private var lastWinnerTime = -Double.infinity

    mutating func observe(_ candidates: [BallCandidate], at time: Double) -> (point: SIMD2<Double>, startsTrack: Bool)? {
        var next: [Track] = []
        for point in candidates {
            nextID += 1
            var best = Track(id: nextID, point: point, velocity: .zero, evidence: point.quality, count: 1,
                             time: time, recentDistance: 0)
            for old in tracks {
                let dt = time - old.time
                guard dt > 0, dt <= 0.105 else { continue }
                let move = point.xy - old.point.xy, dist = simd_length(move)
                let speed = dist/dt
                guard speed >= 26, speed <= 2800 else { continue }
                let err = simd_length(move - old.velocity * dt)
                let limit = 5 + 0.27 * dist + 3700 * dt * dt
                guard old.count == 1 || err <= limit else { continue }
                let cost = old.count == 1 ? min(0.7, dist/190) : err/limit
                let speedEvidence = min(0.95, speed/650) - 0.4
                let agreement = old.count > 1 ? max(0, 1-err/5) : 0
                let score = point.quality + speedEvidence + 0.4*agreement + min(12, old.evidence*0.79) - cost - max(0, dt - 0.04)*9
                guard score > best.evidence else { continue }
                best = Track(id: old.id, point: point, velocity: move/dt, evidence: score, count: old.count+1,
                             time: time, recentDistance: old.recentDistance*0.65 + dist)
            }
            next.append(best)
        }
        // Brief gaps keep alternate hypotheses alive; only an actual current-frame pixel
        // can be returned. Predicted positions are used exclusively for association.
        let sorted = next.sorted { $0.evidence > $1.evidence }
        tracks = Array(sorted.prefix(36)) + Array(tracks.filter { time-$0.time < 0.075 }.prefix(42))
        guard let winner = sorted.first(where: { $0.count >= 3 && $0.evidence >= 7.7 && $0.recentDistance >= 22 && $0.point.quality >= 1.25 })
        else { return nil }
        let starts = winner.id != lastWinnerID || time - lastWinnerTime > 0.105
        lastWinnerID = winner.id
        lastWinnerTime = time
        return (winner.point.unit, starts)
    }
}
