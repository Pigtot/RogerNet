// Match files, timestamped ball observations, and local library discovery.
import Foundation
import AVFoundation

enum StudioImport {
    static func isLocal(_ url: URL) -> Bool {
        url.isFileURL && (url.host?.isEmpty != false || url.host?.lowercased() == "localhost")
    }

    // Limit annotations independently of movies, which AVFoundation reads incrementally.
    static func json(_ url: URL, limit: Int = 64 * 1024 * 1024) throws -> Data {
        guard isLocal(url), try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true
        else { throw StudioError("Choose a regular local observation file.") }
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        guard try file.seekToEnd() <= UInt64(limit) else { throw StudioError("The observation file is too large.") }
        try file.seek(toOffset: 0)
        var data = Data()
        // Recheck as we read in case another app changes the file after the size check.
        while let chunk = try file.read(upToCount: min(1024 * 1024, limit - data.count + 1)), !chunk.isEmpty {
            guard chunk.count <= limit - data.count else { throw StudioError("The observation file is too large.") }
            data.append(chunk)
        }
        return data
    }

    // An inferred match file must resolve inside the folder the user opened.
    static func child(_ url: URL, in folder: URL) throws -> URL {
        let path = url.resolvingSymlinksInPath().standardizedFileURL
        guard isLocal(url), path.deletingLastPathComponent().path == folder.resolvingSymlinksInPath().standardizedFileURL.path
        else { throw StudioError("A paired file points outside the selected match folder.") }
        return path
    }
}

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
        let track = try JSONDecoder().decode(Self.self, from: StudioImport.json(url))
        guard track.schema == 1, !["", ".", ".."].contains(track.movieFile),
              track.movieFile == (track.movieFile as NSString).lastPathComponent,
              track.width > 0, track.height > 0, track.duration.isFinite, track.duration > 0,
              Int(exactly: (track.duration * 100).rounded(.up)) != nil,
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
    var court: CourtCorners? = nil
    var id: URL { url.standardizedFileURL }
    var title: String { track?.title ?? url.deletingPathExtension().lastPathComponent }
    static func == (lhs: Self, rhs: Self) -> Bool { lhs.id == rhs.id }

    static func library(in folder: URL, origin: String) throws -> [Self] {
        let files = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
        return try files.filter { $0.lastPathComponent.hasSuffix(".roger.json") }.sorted { $0.path < $1.path }.map { url in
            let track = try TrackFile.read(StudioImport.child(url, in: folder))
            let movie = try StudioImport.child(folder.appendingPathComponent(track.movieFile), in: folder)
            guard try movie.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
                throw StudioError("The movie paired with \(url.lastPathComponent) is missing.")
            }
            var clip = Clip(url: movie, track: track, origin: origin)
            let poses = movie.deletingPathExtension().appendingPathExtension("players.json")
            if FileManager.default.fileExists(atPath: poses.path) {
                clip.playerTrack = try readPlayers(StudioImport.child(poses, in: folder), matching: track)
            }
            let court = movie.deletingPathExtension().appendingPathExtension("court.json")
            if FileManager.default.fileExists(atPath: court.path) {
                let local = try StudioImport.child(court, in: folder)
                if let layout = try? JSONDecoder().decode(CourtCorners.self, from: StudioImport.json(local, limit: 64 * 1024)),
                   layout.sha256 == nil || layout.sha256 == track.videoSHA256 {
                    clip.court = layout
                }
            }
            return clip
        }.sorted { $0.title.localizedStandardCompare($1.title) == .orderedAscending }
    }

    static func readPlayers(_ url: URL, matching track: TrackFile?) throws -> PlayerTrack {
        let saved = try JSONDecoder().decode(PlayerTrack.self, from: StudioImport.json(url))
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
        guard let t = Int(exactly: (max(0, value) * 100).rounded(.down)) else { return "—" }
        let base = String(t / 6000) + String(format: ":%02d", t / 100 % 60)
        return precise ? base + String(format: ".%02d", t % 100) : base
    }
    static func lead(_ value: Double) -> String {
        value == value.rounded() ? String(Int(value)) : String(format: "%g", value)
    }
}

extension Array where Element == BallObservation {
    // Binary search keeps scrubbing responsive on long movies.
    func observed(since start: Double, through time: Double) -> ArraySlice<BallObservation> {
        var lo = 0, hi = count
        while lo < hi {
            let mid = (lo + hi) / 2
            if self[mid].time <= time { lo = mid + 1 } else { hi = mid }
        }
        var first = lo
        while first > 0 && self[first - 1].time >= start { first -= 1 }
        return self[first..<lo]
    }

    func recent(at time: Double, since start: Double, dense: Bool = false) -> [BallObservation] {
        let window = observed(since: Swift.max(start, time - 1 - 1e-5), through: time)
        guard dense else { return Array(window.suffix(8)) }
        // Keep the latest measured position and the time scale of the model's training input.
        // Eight consecutive 60 fps frames would describe just 0.12 seconds of motion.
        var sampled: [BallObservation] = []
        var last = Double.infinity
        for row in window.reversed() where last - row.time >= 0.12 - 1e-6 {
            sampled.append(row)
            last = row.time
            if sampled.count == 8 { break }
        }
        return sampled.reversed()
    }

    func rawForecastInput(at cutoff: Double, sceneStart: Double, trackStart: Double) -> [BallObservation] {
        let rows = recent(at: cutoff, since: Swift.max(sceneStart, trackStart), dense: true)
        guard rows.count >= 3, let last = rows.last, cutoff - last.time <= 0.1 else { return [] }
        return rows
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
    var playerPoseModel: Data?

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
