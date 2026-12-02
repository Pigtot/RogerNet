// Run the native Vision ball scanner on two clean public movies, then score frame-matched human marks.
import AVFoundation
import CryptoKit
import Foundation

private let timeTolerance = 0.0011

private struct Candidate: Encodable {
    let time: Double
    let xPx, yPx: Double
    let reviewedTime: Double?
    let reviewVisible: Bool?
    let errorPx: Double?
}

private struct DetectionRun: Encodable {
    let movie, sha256: String
    let width, height, sourceFrames, reviewedVisibleFrames, reviewedInvisibleFrames: Int
    let scannerCutTimes: [Double]
    let detectedFrames, detectionsAtVisibleReviews, detectionsAtInvisibleReviews, detectionsAtUnreviewedTimes: Int
    let hitsAtVisibleReviews: Int
    let hitRadiusPx: Double
    let candidates: [Candidate]
}

private struct DetectorReport: Encodable {
    let scanner = "RogerNet VisionBallScanner, unmodified"
    let macOS = ProcessInfo.processInfo.operatingSystemVersionString
    let method = "Scan the full movie from time zero with no annotation input. Score only on the same independently reviewed video frame (up to 1.1 ms timestamp quantization). A hit lies within 1% of the displayed image diagonal from the reviewed ball center."
    let runs: [DetectionRun]
}

@main enum MeasurePublicDetector {
    static func main() async throws {
        guard CommandLine.arguments.count == 3 else { throw StudioError("Pass the built sample app and an output JSON.") }
        let folder = URL(fileURLWithPath: CommandLine.arguments[1]).appendingPathComponent("Contents/Resources/MatchSample")
        var runs: [DetectionRun] = []
        for name in ["djokovic", "vina"] {
            let movie = folder.appendingPathComponent(name + ".mp4")
            let asset = AVURLAsset(url: movie)
            guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw StudioError("Missing video.") }
            let duration = try await asset.load(.duration)
            // Only the clean movie URL and its duration enter the detector.
            let scan = try await VisionBallScanner.scan(movieURL: movie, from: 0, duration: duration.seconds)
            let review = try TrackFile.read(folder.appendingPathComponent(name + ".roger.json"))
            let digest = SHA256.hash(data: try Data(contentsOf: movie)).map { String(format: "%02x", $0) }.joined()
            guard review.videoSHA256 == digest else { throw StudioError("The human marks belong to another movie.") }
            let reader = try AVAssetReader(asset: asset)
            let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
            reader.add(output)
            guard reader.startReading() else { throw StudioError("Could not read video timestamps.") }
            var times: Set<Double> = []
            while let frame = output.copyNextSampleBuffer() {
                if frame.totalSampleSize > 0, frame.outputPresentationTimeStamp.isNumeric { times.insert(frame.outputPresentationTimeStamp.seconds) }
            }
            let ordered = times.sorted()
            guard reader.status == .completed, !ordered.isEmpty,
                  zip(ordered, ordered.dropFirst()).allSatisfy({ $1 - $0 > 2*timeTolerance }) else {
                throw StudioError("Invalid source-frame table for \(name), reader status \(reader.status.rawValue), \(ordered.count) timestamps.")
            }
            func frameIndex(_ instant: Double) throws -> Int {
                guard let closest = ordered.indices.min(by: { abs(instant-ordered[$0]) < abs(instant-ordered[$1]) }),
                      abs(instant-ordered[closest]) <= timeTolerance else { throw StudioError("No match for \(name) mark \(instant)s, nearest \(ordered.min(by: { abs(instant-$0) < abs(instant-$1) }) ?? -1)s. First PTS \(ordered.prefix(4)); last PTS \(ordered.suffix(4))") }
                return closest
            }
            let index = try Dictionary(uniqueKeysWithValues: review.observations.map { (try frameIndex($0.time), $0) })
            let w = Double(review.width), h = Double(review.height), radius = hypot(w, h)*0.01
            let candidates: [Candidate] = try scan.observations.map { mark in
                guard let x = mark.x, let y = mark.y else { throw StudioError("Detector emitted a row without a position.") }
                let row = index[try frameIndex(mark.time)]
                let error = row?.x.flatMap { rx in row?.y.map { ry in hypot((x-rx)*w, (y-ry)*h) } }
                return Candidate(time: mark.time, xPx: x*w, yPx: y*h, reviewedTime: row?.time,
                                 reviewVisible: row?.isVisible, errorPx: error)
            }
            let visible = review.observations.filter(\.isVisible).count
            let run = DetectionRun(movie: movie.lastPathComponent, sha256: digest, width: review.width, height: review.height,
                                   sourceFrames: times.count, reviewedVisibleFrames: visible, reviewedInvisibleFrames: index.count-visible,
                                   scannerCutTimes: scan.cuts, detectedFrames: candidates.count,
                                   detectionsAtVisibleReviews: candidates.filter { $0.reviewVisible == true }.count,
                                   detectionsAtInvisibleReviews: candidates.filter { $0.reviewVisible == false }.count,
                                   detectionsAtUnreviewedTimes: candidates.filter { $0.reviewVisible == nil }.count,
                                   hitsAtVisibleReviews: candidates.compactMap(\.errorPx).filter { $0 <= radius }.count,
                                   hitRadiusPx: radius, candidates: candidates)
            runs.append(run)
            print("\(name): \(run.detectedFrames) detections; \(run.hitsAtVisibleReviews) hits on \(visible) reviewed visible frames.")
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let output = URL(fileURLWithPath: CommandLine.arguments[2])
        try encoder.encode(DetectorReport(runs: runs)).write(to: output, options: .atomic)
    }
}
