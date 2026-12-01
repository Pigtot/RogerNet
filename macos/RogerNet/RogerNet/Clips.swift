// Match files, timestamped ball observations, and local library discovery.
import Foundation
import AVFoundation

struct TrackFile: Codable {
    let schema: Int
    let title: String
    let source: String
    let movieFile: String
    let width: Int
    let height: Int
    let startTime: Double
    let duration: Double
    let observations: [BallObservation]
    let cuts: [Double]
    let observationSource: String?
    var subtitle: String? = nil
    var sourceURL: URL? = nil
    var originalTitle: String? = nil
    var license: String? = nil
    var videoSHA256: String? = nil

    static func read(_ url: URL) throws -> Self {
        let track = try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
        guard track.schema == 1, !track.movieFile.isEmpty,
              track.movieFile == (track.movieFile as NSString).lastPathComponent,
              track.width > 0, track.height > 0, track.duration.isFinite, track.duration > 0,
              track.startTime >= 0, track.startTime < track.duration,
              track.observations.allSatisfy({ mark in
                  guard mark.time.isFinite, mark.time >= 0, mark.time <= track.duration else { return false }
                  switch (mark.x, mark.y) {
                  case let (x?, y?): return (0...1).contains(x) && (0...1).contains(y)
                  case (nil, nil): return true
                  default: return false
                  }
              }), zip(track.observations, track.observations.dropFirst()).allSatisfy({ $0.time < $1.time }),
              track.cuts.allSatisfy({ $0 >= 0 && $0 < track.duration }),
              track.cuts == track.cuts.sorted()
        else { throw StudioError("This track has invalid time, image coordinates, or movie metadata.") }
        return track
    }
}

struct StudioError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

struct Clip: Identifiable, Equatable {
    let url: URL
    let track: TrackFile?
    let origin: String
    var playerTrack: PlayerTrack? = nil
    var id: URL { url.standardizedFileURL }
    var title: String { track?.title ?? url.deletingPathExtension().lastPathComponent }
    static func == (lhs: Self, rhs: Self) -> Bool { lhs.id == rhs.id }

    static func library(in folder: URL, origin: String) throws -> [Self] {
        let files = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
        return try files.filter { $0.lastPathComponent.hasSuffix(".roger.json") }.sorted { $0.path < $1.path }.map { url in
            let track = try TrackFile.read(url)
            let movie = folder.appendingPathComponent(track.movieFile)
            guard FileManager.default.fileExists(atPath: movie.path) else {
                throw StudioError("The movie paired with \(url.lastPathComponent) is missing.")
            }
            var clip = Clip(url: movie, track: track, origin: origin)
            let poses = movie.deletingPathExtension().appendingPathExtension("players.json")
            if FileManager.default.fileExists(atPath: poses.path) {
                clip.playerTrack = try readPlayers(poses, matching: track)
            }
            return clip
        }.sorted { $0.title.localizedStandardCompare($1.title) == .orderedAscending }
    }

    static func readPlayers(_ url: URL, matching track: TrackFile?) throws -> PlayerTrack {
        let saved = try JSONDecoder().decode(PlayerTrack.self, from: Data(contentsOf: url))
        let duration = track?.duration ?? .greatestFiniteMagnitude
        guard saved.schema == 1,
              saved.videoSHA256 == nil || track?.videoSHA256 == nil || saved.videoSHA256 == track?.videoSHA256,
              zip(saved.observations, saved.observations.dropFirst()).allSatisfy({ $0.t < $1.t }),
              saved.observations.allSatisfy({ $0.t >= 0 && $0.t <= duration &&
                  ($0.near?.inFrame ?? true) && ($0.far?.inFrame ?? true) }),
              saved.cuts.allSatisfy({ $0 >= 0 && $0 <= duration }) else {
            throw StudioError("This player track has invalid coordinates, times, or a different movie fingerprint.")
        }
        return saved
    }
}

enum StudioClock {
    static func time(_ value: Double, precise: Bool = false) -> String {
        let t = Int((max(0, value.isFinite ? value : 0) * 100).rounded(.down))
        let base = String(format: "%d:%02d", t / 6000, t / 100 % 60)
        return precise ? base + String(format: ".%02d", t % 100) : base
    }
    static func lead(_ value: Double) -> String {
        value == value.rounded() ? String(Int(value)) : String(format: "%g", value)
    }
}

extension Array where Element == BallObservation {
    // Binary search keeps scrubbing responsive on long movies.
    func recent(at time: Double, since start: Double) -> [BallObservation] {
        var lo = 0, hi = count
        while lo < hi {
            let mid = (lo + hi) / 2
            if self[mid].time <= time { lo = mid + 1 } else { hi = mid }
        }
        return Array(self[Swift.max(0, lo - 8)..<lo].filter { $0.time >= Swift.max(start, time - 1 - 1e-5) })
    }
}

// Store scoped bookmarks, so Finder keeps control of the user's original movies.
struct LibraryState: Codable {
    struct Entry: Codable {
        let bookmark: Data
        let track: TrackFile?
        let players: PlayerTrack?
    }
    var entries: [Entry] = []
    var models: [String: Data] = [:]

    static func bookmark(_ url: URL) throws -> Data {
        try url.bookmarkData(options: [.withSecurityScope, .securityScopeAllowOnlyReadAccess],
                             includingResourceValuesForKeys: nil, relativeTo: nil)
    }
    static func resolve(_ bookmark: Data) throws -> URL {
        var stale = false
        return try URL(resolvingBookmarkData: bookmark, options: [.withSecurityScope, .withoutUI],
                       relativeTo: nil, bookmarkDataIsStale: &stale)
    }
    private static func location() throws -> URL {
        let support = try FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask,
                                                 appropriateFor: nil, create: true)
        let folder = support.appendingPathComponent("RogerNet", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return folder.appendingPathComponent("library.json")
    }
    static func load() throws -> Self {
        let url = try location()
        guard FileManager.default.fileExists(atPath: url.path) else { return Self() }
        return try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
    }
    func save() throws { try JSONEncoder().encode(self).write(to: Self.location(), options: .atomic) }
}
