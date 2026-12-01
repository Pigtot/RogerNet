// Find candidate tennis balls in a movie segment using only frames available by each mark.
import AVFoundation
import Foundation
import Vision

struct BallScan: Sendable {
    var observations: [BallObservation] = []
    var cuts: [Double] = []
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
    /// Seeking starts a fresh scan. Vision needs several frames before it can recognize motion.
    static func scan(movieURL: URL, from start: Double, duration: Double) async throws -> BallScan {
        guard start.isFinite, start >= 0, duration.isFinite, duration > 0 else { throw BallScanError.cannotRead }
        let asset = AVURLAsset(url: movieURL)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw BallScanError.noVideo }
        let transform = try await track.load(.preferredTransform)
        let size = try await track.load(.naturalSize)
        let frame = CGRect(origin: .zero, size: size).applying(transform).standardized
        guard frame.width > 0, frame.height > 0 else { throw BallScanError.noVideo }
        let reader = try AVAssetReader(asset: asset)
        reader.timeRange = CMTimeRange(start: CMTime(seconds: start, preferredTimescale: 60000),
                                       duration: CMTime(seconds: duration, preferredTimescale: 60000))
        let output = AVAssetReaderTrackOutput(track: track, outputSettings:
            [String(kCVPixelBufferPixelFormatTypeKey): kCVPixelFormatType_32BGRA])
        output.alwaysCopiesSampleData = false
        reader.add(output)
        guard reader.startReading() else { throw reader.error ?? BallScanError.cannotRead }
        defer { reader.cancelReading() }

        var result = BallScan()
        var request = trajectoryRequest()
        var previous: CVPixelBuffer?
        var lastMark = -Double.infinity
        var brightAt: [UUID: Double] = [:]
        while let sample = output.copyNextSampleBuffer() {
            try Task.checkCancellation()
            try autoreleasepool {
                let t = CMSampleBufferGetPresentationTimeStamp(sample).seconds
                guard t >= start, t < start + duration, let buffer = CMSampleBufferGetImageBuffer(sample)
                else { return }
                defer { previous = buffer }
                guard let current = Pixels(buffer) else { throw BallScanError.cannotRead }
                let preceding = previous.flatMap { Pixels($0) }
                let cut = preceding.map { current.hasCut(from: $0) } ?? false
                if cut {
                    request = trajectoryRequest()
                    result.cuts.append(t)
                    lastMark = -.infinity
                    brightAt.removeAll()
                }
                let handler = VNImageRequestHandler(cmSampleBuffer: sample, orientation: .up)
                do {
                    try handler.perform([request])
                } catch let e as NSError where e.domain == VNErrorDomain && e.code == VNErrorCode.operationFailed.rawValue {
                    // Vision rejects very noisy/moving backgrounds. This frame supplies no evidence.
                    return
                }
                // M2 trained on sparse annotations. One mark per roughly 0.16 s keeps the
                // last eight accepted rows from collapsing into eight nearly identical frames.
                guard !cut, let preceding else { return }
                brightAt = brightAt.filter { t - $0.value <= 0.14 }
                var bestPoint: CGPoint?
                var bestScore: Double = 0
                for trajectory in request.results ?? [] {
                    // Vision sometimes re-emits an older trajectory. Never retimestamp its last fix.
                    guard abs(trajectory.timeRange.end.seconds - t) < 0.001,
                          let endpoint = trajectory.detectedPoints.last else { continue }
                    let point = CGPoint(x: endpoint.x, y: 1 - endpoint.y)
                    let brightness = current.ballBrightening(at: point, from: preceding)
                    guard brightness >= 50 else { continue }
                    // A onetime flash on a player's shirt can also look like a ball.
                    // Require the same small trajectory to brighten in two recent frames.
                    let confirmed = brightAt.updateValue(t, forKey: trajectory.uuid) != nil
                    let score = brightness * Double(trajectory.confidence)
                    if confirmed, score > bestScore {
                        bestPoint = point
                        bestScore = score
                    }
                }
                guard let point = bestPoint, t - lastMark >= 0.15 else { return }
                // Vision ran on the unrotated encoded buffer. Publish in the movie's displayed orientation.
                let p = CGPoint(x: point.x * size.width, y: point.y * size.height).applying(transform)
                let row = BallObservation(time: t, x: (p.x - frame.minX) / frame.width, y: (p.y - frame.minY) / frame.height)
                if row.isVisible {
                    result.observations.append(row)
                    lastMark = t
                }
            }
        }
        if reader.status == .failed { throw reader.error ?? BallScanError.cannotRead }
        return result
    }

    private static func trajectoryRequest() -> VNDetectTrajectoriesRequest {
        let request = VNDetectTrajectoriesRequest(frameAnalysisSpacing: .zero, trajectoryLength: 5)
        request.objectMinimumNormalizedRadius = 0.0008
        request.objectMaximumNormalizedRadius = 0.008
        return request
    }
}

/// Read-only BGRA access. A rough scene fingerprint rejects camera switches, while a tiny
/// patch at each trajectory endpoint tests for a moving yellow-green ball (not white lines).
private final class Pixels {
    let width: Int, height: Int
    private let buffer: CVPixelBuffer
    private let stride: Int
    private let bytes: UnsafePointer<UInt8>

    init?(_ buffer: CVPixelBuffer) {
        guard CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return nil }
        guard let address = CVPixelBufferGetBaseAddress(buffer) else {
            CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
            return nil
        }
        self.buffer = buffer
        bytes = UnsafeRawPointer(address).assumingMemoryBound(to: UInt8.self)
        width = CVPixelBufferGetWidth(buffer)
        height = CVPixelBufferGetHeight(buffer)
        stride = CVPixelBufferGetBytesPerRow(buffer)
    }

    deinit { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }

    func hasCut(from previous: Pixels) -> Bool {
        guard width == previous.width, height == previous.height else { return true }
        var difference = 0, samples = 0
        for y in Swift.stride(from: 0, to: height, by: max(1, height / 16)) {
            for x in Swift.stride(from: 0, to: width, by: max(1, width / 24)) {
                let i = y * stride + 4 * x
                let j = y * previous.stride + 4 * x
                for channel in 0..<3 { difference += abs(Int(bytes[i + channel]) - Int(previous.bytes[j + channel])) }
                samples += 3
            }
        }
        return difference > 48 * samples
    }

    func ballBrightening(at point: CGPoint, from previous: Pixels) -> Double {
        guard (0...1).contains(point.x), (0...1).contains(point.y) else { return 0 }
        let cx = min(width - 1, Int((point.x * CGFloat(width)).rounded()))
        let cy = min(height - 1, Int((point.y * CGFloat(height)).rounded()))
        let radius = min(10, max(2, Int((Double(height) * 4 / 1080).rounded())))
        var brightest = [0, 0, 0, 0]
        for y in max(0, cy - radius)...min(height - 1, cy + radius) {
            for x in max(0, cx - radius)...min(width - 1, cx + radius) {
                let i = y * stride + 4 * x, j = y * previous.stride + 4 * x
                let b = Int(bytes[i]), g = Int(bytes[i + 1]), r = Int(bytes[i + 2])
                guard g > 120, r > 104, g - b > 18, 2 * r - b > 110 else { continue }
                let change = max(r - Int(previous.bytes[j + 2]), g - Int(previous.bytes[j + 1]))
                if change > brightest[0] { brightest[0] = change; brightest.sort() }
            }
        }
        return Double(brightest.reduce(0, +)) / 4
    }
}
