// Export native proposal features on requested frames. Labels never select candidate locations.
import AVFoundation
import Foundation

@main enum ExportBallProposals {
    private struct Job: Decodable { let movie: URL; let destination: URL; let indices: [Int]? }

    static func main() async throws {
        let jobs = try JSONDecoder().decode([Job].self, from: Data(contentsOf:
            URL(fileURLWithPath: CommandLine.arguments[1])))
        for job in jobs { try await run(job) }
    }

    private static func run(_ job: Job) async throws {
        if FileManager.default.fileExists(atPath: job.destination.path) { return }
        let asset = AVURLAsset(url: job.movie)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw Failure() }
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            String(kCVPixelBufferPixelFormatTypeKey): kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange])
        output.alwaysCopiesSampleData = false
        reader.add(output)
        guard reader.startReading() else { throw reader.error ?? Failure() }
        let frames = job.indices.map(Set.init)
        let scratch = job.destination.appendingPathExtension("partial")
        FileManager.default.createFile(atPath: scratch.path, contents: nil)
        let fh = try FileHandle(forWritingTo: scratch)
        defer { try? fh.close(); reader.cancelReading() }
        var past: [(t: Double, image: CVPixelBuffer)] = []
        var index = -1
        while let sample = output.copyNextSampleBuffer() {
            try autoreleasepool {
                index += 1
                guard let buffer = CMSampleBufferGetImageBuffer(sample) else { throw Failure() }
                let t = CMSampleBufferGetPresentationTimeStamp(sample).seconds
                defer {
                    past.append((t,buffer))
                    while past.count > 1 && past[1].t < t-0.10 { past.removeFirst() }
                }
                guard frames?.contains(index) ?? true, let old = past.last, let earlier = past.first,
                      let image = BallImage(buffer), let prev = BallImage(old.image),
                      let background = BallImage(earlier.image) else { return }
                var floats: [Float] = []
                for proposal in image.proposals(previous: prev, older: background) {
                    floats += [Float(index), Float(CMSampleBufferGetPresentationTimeStamp(sample).seconds), proposal.x, proposal.y]
                    floats += proposal.features
                }
                try floats.withUnsafeBytes { ptr in try fh.write(contentsOf: Data(ptr)) }
            }
        }
        if reader.status == .failed { throw reader.error ?? Failure() }
        try fh.close()
        try FileManager.default.moveItem(at: scratch, to: job.destination)
    }
    struct Failure: Error {}
}
