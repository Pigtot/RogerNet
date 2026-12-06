// Verify exact VFR frame navigation, B-frame edit offsets, audio tails and clip endpoints.
import AVFoundation
import Foundation

@main enum CheckFrameStepper {
    enum Failure: Error { case fixture, wrongTime(String, CMTime, CMTime) }

    static func main() async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let selected = [0, 1, 4, 6, 10]
        for delay in [0, 6] {
            let url = folder.appendingPathComponent("variable-\(delay).mp4")
            let filter = selected.map { "eq(n\\,\($0))" }.joined(separator: "+")
            let ffmpeg = Process()
            ffmpeg.executableURL = URL(fileURLWithPath: "/usr/bin/env")
            ffmpeg.arguments = [
                "ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                "testsrc2=size=160x96:rate=30000/1001:duration=0.5",
                "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono",
                "-vf", "select='\(filter)',setpts=PTS+\(delay)",
                "-fps_mode", "vfr", "-c:v", "libx264", "-bf", "2", "-g", "24",
                "-video_track_timescale", "30000", "-c:a", "aac", "-t", "1", url.path,
            ]
            try ffmpeg.run()
            ffmpeg.waitUntilExit()
            guard ffmpeg.terminationStatus == 0 else { throw Failure.fixture }
            let stepper = FrameStepper(url: url)
            let asset = AVURLAsset(url: url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
            let track = try await asset.loadTracks(withMediaType: .video)[0]
            let segments = try await track.load(.segments)
            guard let mediaEdit = segments.first(where: { !$0.isEmpty }) else { throw Failure.fixture }
            let start = mediaEdit.timeMapping.target.start
            let times = selected.map { start + CMTime(value: Int64($0 * 1001), timescale: 30000) }
            guard mediaEdit.timeMapping.source.start != start, (delay == 0) == (start == .zero) else {
                throw Failure.fixture
            }
            func check(_ at: CMTime, _ dir: FrameStepper.Direction, _ wanted: CMTime) async throws {
                let actual = try await stepper.target(from: at, direction: dir)
                guard actual == wanted else { throw Failure.wrongTime("\(dir) at \(at.seconds)", actual, wanted) }
            }
            for (i, t) in times.enumerated() {
                try await check(t, .previous, times[max(i - 1, 0)])
                try await check(t, .next, times[min(i + 1, times.count - 1)])
            }
            // With the second frame on screen during its long VFR hold, both commands
            // move to adjacent displayed frames, even when paused between sample timestamps.
            let between = times[1] + CMTime(value: 1, timescale: 60)
            try await check(between, .previous, times[0])
            try await check(between, .next, times[2])
            let end = try await asset.load(.duration)
            try await check(end, .previous, times.last!)
            try await check(end, .next, times.last!)
            if delay > 0 {
                try await check(.zero, .previous, times[0])
                try await check(.zero, .next, times[0])
            }
        }
        print("Exact rational frame seeks passed for VFR video, trims, leading gaps and audio-only ends.")
    }
}
