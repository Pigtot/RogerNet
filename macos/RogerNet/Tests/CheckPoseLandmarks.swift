// Score camera-space joints against the unmarked eight-second frame in each local match.
// Build with the app sources and -D ROGERNET_UI_BENCHMARK. Pass the local .app, its
// LocalStudy folder, configs/match_library/pose_spot_check.json, the output path and
// "all" for the full report. A numeric lead preserves the older per-clip JSON shape.
import AppKit
import AVFoundation
import CoreML
import CryptoKit

private struct PoseReview: Decodable {
    struct Movie: Decodable {
        let clip, sha256: String
        let seconds: Double
        let near, far: [String: [[Double]]]
    }
    let movies: [Movie]
}

private struct JointScore: Codable {
    var hits = 0, returned = 0, visible = 0
    var errorSumPixels = 0.0

    mutating func score(_ pose: PlayerPose?, marks: [String: [[Double]]], size: CGSize) {
        guard let head = marks["head_box"] else { return }
        let tolerance = 0.3 * hypot(head[0][0]-head[1][0], head[0][1]-head[1][1])
        for (name, a, b) in [("shoulders", PlayerPose.Joint.leftShoulder, PlayerPose.Joint.rightShoulder),
                             ("knees", .leftKnee, .rightKnee), ("ankles", .leftAnkle, .rightAnkle)] {
            guard let pair = marks[name] else { continue }
            visible += 2
            let points = [a, b].compactMap { pose?.joints[$0] }
            if points.isEmpty { continue }
            func error(_ p: PlayerPoint, _ xy: [Double]) -> Double {
                hypot(p.x * size.width - xy[0], p.y * size.height - xy[1])
            }
            // The spot marks do not distinguish anatomical left and right. One prediction
            // can match only one target. Missing joints remain in the visible denominator.
            let direct = zip(points, pair).map { error($0, $1) }
            let swapped = zip(points, pair.reversed()).map { error($0, $1) }
            let errors = direct.reduce(0,+) <= swapped.reduce(0,+) ? direct : swapped
            returned += errors.count
            hits += errors.filter { $0 <= tolerance }.count
            errorSumPixels += errors.reduce(0,+)
        }
    }
}

private struct LandmarkReport: Encodable {
    struct Timing: Encodable {
        let targetSeconds, leadSeconds, requestedCutoff, measuredInput: Double
        let issuedTarget: Double?
    }
    let referenceSHA256, jointWeightsSHA256, placementSHA256: String
    let protocolNote = """
    A single assessor marked visible joint pairs in one frame per movie before viewing model output. \
    Each hit falls within 0.3 times that player's head-box diagonal. Missing predictions count against \
    the visible denominator. Paired limbs allow left/right swaps. Mean pixel error divides errorSumPixels \
    by returned. Hold repeats the input pose at cutoffs with a forecast aligned to within one video frame. \
    An omitted issuedTarget means no aligned forecast. Observed uses Vision on the exact target image. \
    The app uses raw video with ball detection off. After scanning, each cutoff is sought again so \
    the paused Vision measurement has the same preceding track available regardless of scan speed. \
    The placement hash covers foot_placement_v1 metadata \
    serialized by Foundation JSONSerialization with sortedKeys.
    """
    let movie_count: Int
    var clips = [String: [String: JointScore]]()
    var timing = [String: [Timing]]()
    var totals = [String: JointScore]()
}

private func digest(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

@main @MainActor enum CheckPoseLandmarks {
    static func main() async {
        do { try await run() }
        catch {
            FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
            exit(EXIT_FAILURE)
        }
    }

    static func run() async throws {
        let args = CommandLine.arguments
        guard args.count == 5 || args.count == 6 else {
            throw StudioError("Pass the local app, movie folder, reference JSON, output JSON, and optional lead (0.5, 1, 3 or all).")
        }
        let requested = args.count == 6 ? args[5] : "3"
        let leads: [Double]
        if requested == "all" { leads = PlayerPoseTransformer.horizons.sorted(by: >) }
        else if let lead = Double(requested), PlayerPoseTransformer.horizons.contains(lead) { leads = [lead] }
        else { throw StudioError("Unsupported pose forecast lead.") }
        NSApplication.shared.setActivationPolicy(.prohibited)
        let resources = URL(fileURLWithPath: args[1]).appendingPathComponent("Contents/Resources")
        let folder = URL(fileURLWithPath: args[2])
        let reference = try Data(contentsOf: URL(fileURLWithPath: args[3]))
        let review = try JSONDecoder().decode(PoseReview.self, from: reference)
        let localPose = resources.appendingPathComponent("LocalStudy/PlayerPoseForecast.mlmodelc")
        guard FileManager.default.fileExists(atPath: localPose.path) else {
            throw StudioError("Missing the local match-trained pose model at " + localPose.path)
        }
        let model = try MLModel(contentsOf: localPose)
        let fields = model.modelDescription.metadata[.creatorDefinedKey] as? [String: String]
        guard let placement = fields?["foot_placement_v1"] else { throw StudioError("Missing local foot placement.") }
        let object = try JSONSerialization.jsonObject(with: Data(placement.utf8))
        let sorted = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        let weights = try Data(contentsOf: localPose.appendingPathComponent("weights/weight.bin"))
        var report = LandmarkReport(referenceSHA256: digest(reference), jointWeightsSHA256: digest(weights),
                                    placementSHA256: digest(sorted), movie_count: review.movies.count)
        let studio = Studio(resources: resources, rememberWorkspace: false)
        guard studio.hasPoseModel else { throw StudioError("The local pose Transformer is required.") }
        // The independent ball detector contributes nothing to a player forecast.
        // Wait for the pose lane alone, including the measured paused frame.
        studio.setTracking(false)
        studio.setPlayerPoses(true)
        for movie in review.movies {
            let url = folder.appendingPathComponent(movie.clip + ".mp4")
            guard digest(try Data(contentsOf: url)) == movie.sha256 else {
                throw StudioError("Movie differs from the reference for " + movie.clip)
            }
            // Issue in chronological order, saving each prediction before seeking onward.
            // The app can reuse scanned rows. Every forecast ends at the displayed frame.
            var pairs = [(String, PlayerPair?)]()
            for (index, lead) in leads.enumerated() {
                studio.poseLead = lead
                let suffix = lead == 0.5 ? "0.5s" : "\(Int(lead))s"
                let cutoff = movie.seconds - lead
                if index == 0 {
                    studio.select(Clip(url: url, track: nil, origin: "Imported"), openingAt: cutoff)
                } else { studio.seek(cutoff) }
                try await wait(studio, clip: movie.clip, cutoff: cutoff)
                // A first seek can finish measuring the paused image before the tracker
                // has supplied its causal identity prior. Repeat once after scanning settles.
                studio.seek(cutoff)
                try await wait(studio, clip: movie.clip, cutoff: cutoff)
                guard let input = studio.playerPoseFrame(at: studio.time), input.t <= cutoff + 0.00002 else {
                    throw StudioError("Missing causal paused frame for " + movie.clip)
                }
                let issued = studio.predictedPose.flatMap {
                    abs($0.t - movie.seconds) <= studio.frameDuration + 0.00002 ? $0 : nil
                }
                if let issued, abs(issued.t - lead - input.t) > 0.00002 {
                    throw StudioError("Prediction and paused input do not align for " + movie.clip)
                }
                pairs.append(("forecast" + suffix, issued))
                pairs.append(("hold" + suffix, issued == nil ? nil : input))
                report.timing[movie.clip, default: []].append(.init(targetSeconds: movie.seconds, leadSeconds: lead,
                    requestedCutoff: cutoff, measuredInput: input.t, issuedTarget: issued?.t))
                print("\(movie.clip) requested \(cutoff), input \(input.t), issued target \(issued?.t.description ?? "absent")")
            }
            let generator = AVAssetImageGenerator(asset: AVURLAsset(url: url))
            generator.appliesPreferredTrackTransform = true
            generator.requestedTimeToleranceBefore = .zero
            generator.requestedTimeToleranceAfter = .zero
            // Query inside the frame's presentation interval. A rounded decimal timestamp
            // can land just before its rational boundary in an edited MP4.
            let frame = try await generator.image(at: CMTime(seconds: movie.seconds + studio.frameDuration/3,
                                                              preferredTimescale: 1_000_000))
            guard abs(frame.actualTime.seconds - movie.seconds) < 0.0001 else {
                throw StudioError("Frame mismatch in \(movie.clip): reference \(movie.seconds), decoded \(frame.actualTime.seconds).")
            }
            let actual = try await PlayerMotionScanner.targetFrame(frame.image, at: frame.actualTime.seconds,
                                                                   prior: studio.playerPoseFrame(at: movie.seconds))
            var clipScores = [String: JointScore]()
            pairs.append(("observed", actual))
            for (source, pair) in pairs {
                for (side, pose, marks) in [("near", pair?.nearPose, movie.near), ("far", pair?.farPose, movie.far)] {
                    let key = source + "_" + side
                    clipScores[key, default: JointScore()].score(pose, marks: marks, size: studio.size)
                }
            }
            report.clips[movie.clip] = clipScores
            for (key, score) in clipScores {
                report.totals[key, default: JointScore()].hits += score.hits
                report.totals[key, default: JointScore()].returned += score.returned
                report.totals[key, default: JointScore()].visible += score.visible
                report.totals[key, default: JointScore()].errorSumPixels += score.errorSumPixels
            }
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try requested == "all" ? encoder.encode(report) : encoder.encode(report.clips)
        try data.write(to: URL(fileURLWithPath: args[4]), options: .atomic)
    }

    static func wait(_ studio: Studio, clip: String, cutoff: Double) async throws {
        let end = ContinuousClock.now.advanced(by: .seconds(60))
        while true {
            if let issue = studio.error ?? studio.scanIssue ?? studio.poseIssue { throw StudioError(clip + " " + issue) }
            if studio.ready && !studio.isSeeking && !studio.scanning && studio.measuredPausedPose &&
                !studio.computingPlayerPose && abs(studio.time - cutoff) < 0.001 { return }
            if ContinuousClock.now > end {
                throw StudioError("\(clip) timed out at \(studio.time), requested \(cutoff), ready \(studio.ready), " +
                                  "seeking \(studio.isSeeking), scanning \(studio.scanning), measured \(studio.measuredPausedPose), " +
                                  "forecast running \(studio.computingPlayerPose).")
            }
            try await Task.sleep(for: .milliseconds(25))
        }
    }
}
