// Export native forecasts at causal post-strike issue times without opening match labels.
import CryptoKit
import Foundation

@main enum ReplayShotPhase {
    struct Job: Decodable {let name,part,source,raw,dest,sha:String; let segmented:Bool}
    struct Raw: Decodable {let observations:[BallObservation];let duration:Double; let cuts,trackStarts:[Double]}
    struct Strike: Encodable {let contact,available:Int;let start:Double}
    struct Issue: Encodable {let t,contact:Int;let start:Double;let xy:[[Double]]}
    struct File: Encodable {let sha:String;let strikes:[Strike];let issues:[Issue]}
    static func main() async throws {
        let a=CommandLine.arguments,res=URL(fileURLWithPath:a[1])
        let model=try BallForecaster(modelURL:res.appendingPathComponent("LongForecast.mlmodelc"))
        let half=try HalfSecondForecaster(modelURL:res.appendingPathComponent("HalfSecondForecast.mlmodelc"))
        let engine=ModelComparisonEngine(models:[.transformer:model],specialist:half)
        let hints=try RacketHitHints(url:res.appendingPathComponent("LocalStudy/ContactTiming.bin"))
        let jobs=try JSONDecoder().decode([Job].self,from:Data(contentsOf:URL(fileURLWithPath:a[2])))
        for job in jobs {
            let data=try Data(contentsOf:URL(fileURLWithPath:job.raw))
            guard SHA256.hash(data:data).map({String(format:"%02x",$0)}).joined()==job.sha else {throw CocoaError(.fileReadCorruptFile)}
            let raw=try JSONDecoder().decode(Raw.self,from:data)
            var boundaries=Set([0.0,raw.duration]+raw.cuts+raw.trackStarts)
            if job.segmented {
                var chunk = -1
                for m in raw.observations where Int(m.time/5) != chunk {chunk=Int(m.time/5);boundaries.insert(m.time)}
                for q in stride(from:0.0,to:raw.duration,by:5) {boundaries.insert(q)}
            }
            let bounds=boundaries.filter{$0>=0 && $0<=raw.duration}.sorted()
            var events=[Strike](),issues=[Issue]()
            for (start,end) in zip(bounds,bounds.dropFirst()) where end>start {
                let rows=raw.observations.observed(since:start,through:end.nextDown)
                let hs=hints.scan(rows,since:start,through:end-1e-7,agreement:true)
                for (index,h) in hs.enumerated() {
                    let hit=Int(round(h.contact*30)), known=Int(round(h.availableAt*30))
                    events.append(Strike(contact:hit,available:known,start:start))
                    let next=index+1<hs.count ? hs[index+1].availableAt : end
                    let deltas=Array(stride(from:9,through:27,by:2))+Array(stride(from:30,through:45,by:3))
                    for delta in deltas {
                        let f=hit+delta,t=Double(f)/30
                        guard t>=h.availableAt && t<min(end,next) else {continue}
                        let past=rows.filter{$0.time>h.contact && $0.time<=t && $0.isVisible}
                        var first:Double?,prior:Double?,count=0
                        for m in past {
                            if let prior,m.time-prior>0.24 {first=nil;count=0}
                            first=first ?? m.time;prior=m.time;count+=1
                        }
                        guard count>=3,let first,let prior,prior-first>=0.065,t-prior<=0.24 else {continue}
                        let scene=raw.cuts.last(where:{$0<=t}) ?? 0
                        let src=raw.observations.rawForecastInput(at:t,sceneStart:scene,trackStart:start)
                        guard !src.isEmpty,let pts=try await engine.compare(at:t,observations:src,sceneStart:scene,methods:[.transformer])[.transformer],pts.map(\.horizon)==BallForecaster.forecastHorizons else {continue}
                        issues.append(Issue(t:f,contact:hit,start:start,xy:pts.map{[$0.x,$0.y]}))
                    }
                }
            }
            let enc=JSONEncoder();try enc.encode(File(sha:job.sha,strikes:events,issues:issues)).write(to:URL(fileURLWithPath:job.dest),options:.atomic)
        }
    }
}
