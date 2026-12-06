// Produce the same timestamped player tracks used when the app opens an unmarked movie.
import AVFoundation
import Foundation

private struct ReviewedPlayers: Decodable {
    let observations: [PlayerPair]
}

@main enum ScanPlayers {
    static func main() async throws {
        guard (3...4).contains(CommandLine.arguments.count) else {
            throw NSError(domain: "RogerNet", code: 1, userInfo: [NSLocalizedDescriptionKey: "Pass a movie and an output .players.json path."])
        }
        let movie = URL(fileURLWithPath: CommandLine.arguments[1])
        let seconds = try await AVURLAsset(url: movie).load(.duration).seconds
        var anchors: [PlayerPair] = []
        if CommandLine.arguments.count == 4 {
            let data = try Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[3]))
            anchors = try JSONDecoder().decode(ReviewedPlayers.self, from: data).observations
        }
        let track = try await PlayerMotionScanner.scan(movieURL: movie, from: 0, duration: seconds, anchors: anchors)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        try encoder.encode(track).write(to: URL(fileURLWithPath: CommandLine.arguments[2]), options: .atomic)
        let near = track.observations.filter { $0.near != nil }.count
        let far = track.observations.filter { $0.far != nil }.count
        print("At \(track.observations.count) frame times, found \(near) near-player and \(far) far-player foot positions.")
    }
}
