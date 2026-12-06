// Check local import boundaries with an ordinary annotation file and a temporary library.
import Foundation

@main enum CheckImportLimits {
    static func rejected(_ read: () throws -> Void) -> Bool {
        do { try read(); return false } catch { return true }
    }

    static func main() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let folder = root.appendingPathComponent("match")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = folder.appendingPathComponent("track.json")
        let data = Data("{}".utf8)
        try data.write(to: file)
        precondition(StudioImport.isLocal(file))
        precondition(!StudioImport.isLocal(URL(string: "https://example.invalid/movie.mp4")!))
        let allowed = try StudioImport.json(file, limit: data.count)
        precondition(allowed == data)
        precondition(rejected { _ = try StudioImport.json(file, limit: data.count - 1) })
        precondition(rejected { _ = try StudioImport.json(folder) })
        let child = try StudioImport.child(file, in: folder)
        precondition(child == file.resolvingSymlinksInPath().standardizedFileURL)
        let outside = root.appendingPathComponent("other.json")
        try data.write(to: outside)
        let link = folder.appendingPathComponent("other.json")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: outside)
        precondition(rejected { _ = try StudioImport.child(link, in: folder) })
        precondition(StudioClock.time(65.25, precise: true) == "1:05.25")
        precondition(StudioClock.time(.greatestFiniteMagnitude) == "—")
        print("Passed local URL, regular file, byte limit, folder boundary and safe time formatting checks.")
        if let path = CommandLine.arguments.dropFirst().first {
            let model = try PlayerPoseTransformer(modelURL: URL(fileURLWithPath: path))
            // Fixed observations exercise the public model's output type and dimensions.
            // These are test inputs, not an assessment of real-match forecasting accuracy.
            let foot = PlayerPoint(x: 0.5, y: 0.75)
            let joints = Dictionary(uniqueKeysWithValues: PlayerPose.visionJoints.enumerated().map { index, item in
                (item.0, PlayerPoint(x: 0.49 + Double(index % 3) * 0.01, y: 0.54 + Double(index) * 0.009))
            })
            guard let pose = PlayerPose(joints: joints) else { throw StudioError("Missing test pose.") }
            let rows = (0...5).map { PlayerPair(t: Double($0) / 5, near: foot, far: foot, nearPose: pose, farPose: pose) }
            let result = try model.forecast(at: 1, observations: rows, sceneStart: 0)
            for forecasts in [result.near, result.far] {
                precondition(forecasts.map(\.horizon) == [0.5, 1, 3])
                precondition(forecasts.allSatisfy { $0.pose.joints.values.allSatisfy(\.inFrame) })
            }
            print("Archived pose model returned three forecast times for both players.")
        }
    }
}
