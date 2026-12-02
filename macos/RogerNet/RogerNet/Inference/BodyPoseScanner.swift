// Read one player's 3D body pose from movie frames with Apple Vision, on this Mac.
//
// Vision's 3D body pose works on a person who fills the picture, so each frame is cropped around
// the player's tracked feet first (the same foot track that draws the player paths). On the public
// broadcast samples a full frame found a player in 1 of 6 tries; a crop found the near player in
// 5 of 6 and the far player in 13 of 14 (Tests/CheckBodyForecast.swift measures it again).
//
// Vision reports every frame around the hips, turned so the hips always face the same way:
// hips along x (left hip on +x), y up, facing +z. RogerNet's body model was trained on exactly
// that view of motion capture (windows.hip_frame), after renaming axes to facing +x, left +y, z up.
// Vision scales each body to a 1.8 m reference height unless it can measure depth.
import AVFoundation
import CoreGraphics
import Foundation
import Vision
import simd

enum CourtSide: String, CaseIterable, Identifiable, Sendable {
    case near = "Near player", far = "Far player"
    var id: Self { self }
}

struct BodyPoseSample: Sendable {
    let t: Double
    let pose: BodyPose
}

enum BodyPoseScanner {
    /// Vision joints in RogerNet order. Head: Vision's head centre stands in for the mocap head
    /// base ("nose" slot) and its head top for the head-top end site; both are approximate.
    static let joints: [VNHumanBodyPose3DObservation.JointName] = [
        .root, .rightHip, .rightKnee, .rightAnkle, .leftHip, .leftKnee, .leftAnkle, .spine,
        .centerShoulder, .centerHead, .topHead, .leftShoulder, .leftElbow, .leftWrist,
        .rightShoulder, .rightElbow, .rightWrist,
    ]

    /// Vision (left +x, up +y, facing +z) → RogerNet (facing +x, left +y, up +z): a pure rotation.
    static func pose(_ observation: VNHumanBodyPose3DObservation) -> BodyPose? {
        var pose: BodyPose = []
        for joint in joints {
            guard let point = try? observation.recognizedPoint(joint) else { return nil }
            let c = point.position.columns.3
            pose.append(SIMD3(Double(c.z), Double(c.x), Double(c.y)))
        }
        return pose
    }

    /// The player's feet at time t (image fractions, top-left origin), interpolated between
    /// tracked rows no more than 0.45 s apart.
    static func foot(at t: Double, side: CourtSide, rows: [PlayerPair]) -> PlayerPoint? {
        func point(_ row: PlayerPair) -> PlayerPoint? { side == .near ? row.near : row.far }
        var low = 0, high = rows.count
        while low < high {
            let mid = low + (high - low) / 2
            if rows[mid].t <= t { low = mid + 1 } else { high = mid }
        }
        let before = rows[..<low].last { point($0) != nil }
        let after = rows[low...].first { point($0) != nil }
        switch (before, after) {
        case let (b?, a?) where a.t - b.t <= 0.45:
            let p = point(b)!, q = point(a)!
            let f = a.t > b.t ? (t - b.t) / (a.t - b.t) : 0
            return PlayerPoint(x: p.x + (q.x - p.x) * f, y: p.y + (q.y - p.y) * f)
        case let (b?, _) where t - b.t <= 0.12: return point(b)
        case let (_, a?) where a.t - t <= 0.12: return point(a)
        default: return nil
        }
    }

    /// Square crop with the feet near its bottom and room for a raised racket arm (pixels,
    /// top-left origin). `height` is the player's standing height as a fraction of the frame.
    static func crop(foot: PlayerPoint, height: Double, image: CGSize) -> CGRect {
        let side = max(64, height * image.height * 1.5)
        return CGRect(x: foot.x * image.width - side / 2, y: foot.y * image.height - side * 0.85,
                      width: side, height: side).integral
            .intersection(CGRect(origin: .zero, size: image))
    }

    /// First guess of standing height before Vision has measured this player (broadcast end view).
    static func initialHeight(_ side: CourtSide) -> Double { side == .near ? 0.24 : 0.11 }

    struct Scan: Sendable {
        let samples: [BodyPoseSample]
        let frames: Int  // decoded frames in the range
        let footless: Int  // of those, frames with no tracked foot position for this player
    }

    /// Decode every video frame in [start, end] and keep the frames where Vision found the player.
    static func scan(movie: URL, from start: Double, to end: Double, side: CourtSide, feet: [PlayerPair],
                     progress: (@Sendable (Double) -> Void)? = nil) async throws -> Scan {
        let asset = AVURLAsset(url: movie)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw StudioError("This movie has no video track.")
        }
        let rate = Double(try await track.load(.nominalFrameRate))
        let step = 1 / (rate.isFinite && rate > 1 ? rate : 30)
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.requestedTimeToleranceBefore = .zero
        generator.requestedTimeToleranceAfter = .zero
        var height = initialHeight(side)
        var samples: [BodyPoseSample] = []
        var frames = 0, footless = 0
        var lastTime = -Double.infinity
        let count = max(1, Int(((end - start) / step).rounded()) + 1)
        for k in 0..<count {
            try Task.checkCancellation()
            progress?(Double(k) / Double(count))
            let requested = start + Double(k) * step
            guard let (image, actual) = try? await generator.image(at: CMTime(seconds: requested, preferredTimescale: 6000))
            else { continue }
            let t = actual.seconds
            guard t > lastTime + step / 2 else { continue }  // the same decoded frame twice
            lastTime = t
            frames += 1
            let size = CGSize(width: image.width, height: image.height)
            guard let foot = foot(at: t, side: side, rows: feet) else { footless += 1; continue }
            // The learned height first; if Vision sees nobody, a wider crop at the first guess
            // (a lunging or jumping player overflows a tight crop).
            var found: (VNHumanBodyPose3DObservation, CGImage)?
            for guess in [height, max(height, initialHeight(side)) * 1.35] {
                guard let cropped = image.cropping(to: crop(foot: foot, height: guess, image: size)) else { continue }
                let request = VNDetectHumanBodyPose3DRequest()
                try? VNImageRequestHandler(cgImage: cropped, options: [:]).perform([request])
                if let body = request.results?.first { found = (body, cropped); break }
            }
            guard let (body, cropped) = found, let pose = pose(body) else { continue }
            samples.append(BodyPoseSample(t: t, pose: pose))
            // Learn this player's height in the picture for the next crop (Vision points are
            // fractions of the crop, bottom-left origin).
            if let top = try? body.pointInImage(.topHead), let l = try? body.pointInImage(.leftAnkle),
               let r = try? body.pointInImage(.rightAnkle) {
                let measured = (top.y - min(l.y, r.y)) * Double(cropped.height) / size.height * 1.08
                if measured.isFinite && measured > 0 { height = min(0.6, max(0.03, 0.5 * height + 0.5 * measured)) }
            }
        }
        progress?(1)
        return Scan(samples: samples, frames: frames, footless: footless)
    }

    /// Gaussian average over neighbouring Vision frames (sigma in seconds). Vision reads each frame
    /// on its own, so joints jitter by several centimetres from frame to frame, and the network
    /// reads velocities. Only frames passed in are used: at the cutoff the average is one-sided.
    static func smooth(_ samples: [BodyPoseSample], sigma: Double) -> [BodyPoseSample] {
        guard sigma > 0 else { return samples }
        return samples.map { s in
            var sum = [SIMD3<Double>](repeating: .zero, count: s.pose.count), total = 0.0
            for o in samples where abs(o.t - s.t) <= 2.5 * sigma {
                let w = exp(-0.5 * pow((o.t - s.t) / sigma, 2))
                for j in sum.indices { sum[j] += o.pose[j] * w }
                total += w
            }
            return BodyPoseSample(t: s.t, pose: sum.map { $0 / total })
        }
    }

    /// 50 Hz poses for the second ending at `cutoff`, linearly interpolated between Vision frames
    /// (smoothed with `sigma`, using frames up to the cutoff only).
    /// Nil when the player was missed for more than `maxGap` seconds or near either end.
    static func resample(_ samples: [BodyPoseSample], endingAt cutoff: Double,
                         frames: Int = BodyForecaster.prefixFrames, fps: Double = BodyForecaster.fps,
                         maxGap: Double = 0.2, sigma: Double = 0.04) -> [BodyPose]? {
        let s = smooth(samples.filter { $0.t <= cutoff + 1e-6 }.sorted { $0.t < $1.t }, sigma: sigma)
        guard let first = s.first, let last = s.last,
              first.t <= cutoff - Double(frames - 1) / fps + 0.07, last.t >= cutoff - 0.07
        else { return nil }
        var out: [BodyPose] = []
        var i = 0
        for k in 0..<frames {
            let t = cutoff - Double(frames - 1 - k) / fps
            while i + 1 < s.count && s[i + 1].t <= t { i += 1 }
            let a = s[i], b = s[min(i + 1, s.count - 1)]
            if t <= a.t || b.t <= a.t {
                out.append(a.pose)  // at or beyond an end: hold the nearest measured pose
                continue
            }
            guard b.t - a.t <= maxGap else { return nil }
            let f = (t - a.t) / (b.t - a.t)
            out.append(zip(a.pose, b.pose).map { $0 + ($1 - $0) * f })
        }
        return out
    }

    /// The measured pose nearest `t` (within one video frame), in its own hip frame.
    static func measured(_ samples: [BodyPoseSample], at t: Double, tolerance: Double = 0.034) -> BodyPose? {
        guard let best = samples.min(by: { abs($0.t - t) < abs($1.t - t) }), abs(best.t - t) <= tolerance
        else { return nil }
        return BodyForecaster.hipFrame(best.pose)
    }
}
