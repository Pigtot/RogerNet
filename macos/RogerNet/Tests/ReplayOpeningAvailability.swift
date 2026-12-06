// Check research availability masks against actual single-model requests on bare-movie timelines.
import Foundation

@main enum ReplayOpeningAvailability {
    struct Raw: Decodable {
        let observations:[BallObservation]
        let cuts,trackStarts:[Double]
        let chunkSeconds,duration:Double
    }
    struct Audit: Encodable {
        let id:String
        let states:[Int] // 0 silent, 1 half second only, 2 all long-head horizons
    }
    static func main() async throws {
        let args=CommandLine.arguments
        guard args.count>=4 else {throw CocoaError(.fileReadInvalidFileName)}
        let res=URL(fileURLWithPath:args[1])
        let model=try BallForecaster(modelURL:res.appendingPathComponent("LongForecast.mlmodelc"))
        let half=try HalfSecondForecaster(modelURL:res.appendingPathComponent("HalfSecondForecast.mlmodelc"))
        let worker=ModelComparisonEngine(models:[.transformer:model],specialist:half)
        var result=[Audit]()
        for path in args.dropFirst(3) {
            let url=URL(fileURLWithPath:path)
            let r=try JSONDecoder().decode(Raw.self,from:Data(contentsOf:url))
            var starts=Set(r.trackStarts),chunk = -1
            for m in r.observations where Int(m.time/r.chunkSeconds) != chunk {
                chunk=Int(m.time/r.chunkSeconds);starts.insert(m.time)
            }
            let boundaries=starts.sorted()
            var states=[Int]()
            for tick in 0..<Int(ceil(r.duration*12)) {
                let t=Double(tick)/12, scene=r.cuts.last(where:{$0<=t}) ?? 0
                let start=max(scene,boundaries.last(where:{$0<=t}) ?? scene)
                let rows=r.observations.rawForecastInput(at:t,sceneStart:scene,trackStart:start)
                guard rows.filter(\.isVisible).count>=2 else {states.append(0);continue}
                let pts=try await worker.compare(at:t,observations:rows,sceneStart:scene,methods:[.transformer],allowEarlyHalf:true)[.transformer] ?? []
                states.append(pts.contains(where:{$0.horizon==3}) ? 2 : pts.contains(where:{$0.horizon==0.5}) ? 1 : 0)
            }
            result.append(Audit(id:url.lastPathComponent.replacingOccurrences(of:".detections.json",with:""),states:states))
        }
        try JSONEncoder().encode(result).write(to:URL(fileURLWithPath:args[2]),options:.atomic)
    }
}
