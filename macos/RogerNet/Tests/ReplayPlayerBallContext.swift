// Replay deployed ball forecasts and extract causal player observations without reading any scoring labels.
import AVFoundation
import CryptoKit
import Foundation

@main enum ReplayPlayerBallContext {
    struct Job: Decodable { let name, movie, raw, output: String }
    struct Raw: Decodable {
        let observations: [BallObservation]
        let cuts, trackStarts: [Double]
        let chunkSeconds, duration: Double
        let movieSHA256: String
    }
    struct Issue: Codable { let tick: Int; let xy: [[Double]] }
    struct Replay: Encodable {
        let movieSHA256, rawSHA256, probeSHA256: String
        let issues: [Issue]
        let players: [PlayerPair]
        let playerCuts: [Double]
    }
    static func digest(_ data: Data) -> String { SHA256.hash(data:data).map{String(format:"%02x",$0)}.joined() }
    static func main() async throws {
        let args = CommandLine.arguments
        let resources = URL(fileURLWithPath: args[1])
        let model = try BallForecaster(modelURL: resources.appendingPathComponent("LongForecast.mlmodelc"))
        let half = try HalfSecondForecaster(modelURL: resources.appendingPathComponent("HalfSecondForecast.mlmodelc"))
        let engine = ModelComparisonEngine(models:[.transformer:model],specialist:half)
        let jobs = try JSONDecoder().decode([Job].self,from:Data(contentsOf:URL(fileURLWithPath:args[2])))
        let probe = digest(try Data(contentsOf:URL(fileURLWithPath:args[0])))
        for job in jobs {
            let rawData = try Data(contentsOf:URL(fileURLWithPath:job.raw))
            let raw = try JSONDecoder().decode(Raw.self,from:rawData)
            let movie = URL(fileURLWithPath:job.movie)
            guard digest(try Data(contentsOf:movie,options:.mappedIfSafe)) == raw.movieSHA256 else { throw CocoaError(.fileReadCorruptFile) }
            var boundaries = Set(raw.trackStarts), chunk = -1
            for m in raw.observations where Int(m.time/raw.chunkSeconds) != chunk {
                chunk=Int(m.time/raw.chunkSeconds); boundaries.insert(m.time)
            }
            let bounds=boundaries.sorted()
            var issued=[Issue]()
            for tick in 0..<Int(ceil(raw.duration*12)) {
                let t=Double(tick)/12, shot=raw.cuts.last(where:{$0 <= t}) ?? 0
                let start=max(shot,bounds.last(where:{$0 <= t}) ?? shot)
                let rows=raw.observations.rawForecastInput(at:t,sceneStart:shot,trackStart:start)
                guard !rows.isEmpty, let out = try await engine.compare(at:t,observations:rows,sceneStart:shot,methods:[.transformer])[.transformer],
                      out.map(\.horizon)==BallForecaster.forecastHorizons else { continue }
                issued.append(Issue(tick:tick,xy:out.map{[$0.x,$0.y]}))
            }
            var memory:PlayerMotionScanner.Continuation?, players=[PlayerPair](), cuts=[Double]()
            for start in stride(from:0.0,to:raw.duration,by:5) {
                let pass=try await PlayerMotionScanner.scanChunk(movieURL:movie,from:start,until:min(start+5,raw.duration),continuing:memory)
                players += pass.track.observations.filter{$0.t >= start}
                cuts += pass.track.cuts.filter{$0 >= start}
                memory=pass.continuation
            }
            let out=Replay(movieSHA256:raw.movieSHA256,rawSHA256:digest(rawData),probeSHA256:probe,
                           issues:issued,players:players,playerCuts:cuts)
            try JSONEncoder().encode(out).write(to:URL(fileURLWithPath:job.output),options:.atomic)
            print(job.name,issued.count,players.count)
        }
    }
}
