// Replay the private model before and after reference racket strikes, and check the native temporal classifier.
import Foundation
@main enum ReplayHitTiming {
    struct Clip: Decodable {let name, part:String;let observations:[BallObservation];let hits:[Int];let cuts,starts:[Double];let frames:Int}
    struct Row: Encodable {let name,part,condition:String;let hit,issue,target:Int;let xy:[Double]?}
    struct Alerts: Encodable {let name:String;let research,resetAtTrack:[Int]}
    struct Output: Encodable {let rows:[Row];let alerts:[Alerts]}
    static func main() async throws {
        let a=CommandLine.arguments, res=URL(fileURLWithPath:a[1])
        let hints=try RacketHitHints(url:URL(fileURLWithPath:a[2]))
        let model=try BallForecaster(modelURL:res.appendingPathComponent("LongForecast.mlmodelc"))
        let specialist=try HalfSecondForecaster(modelURL:res.appendingPathComponent("HalfSecondForecast.mlmodelc"))
        let engine=ModelComparisonEngine(models:[.transformer:model],specialist:specialist)
        let clips=try JSONDecoder().decode([Clip].self,from:Data(contentsOf:URL(fileURLWithPath:a[3])))
        var rows=[Row](),alerts=[Alerts]()
        for c in clips {
            let end=Double(c.frames-1)/30
            if c.part=="raw" {
                let research=hints.scan(c.observations[...],since:0,through:end)
                let boundaries=Set([0.0]+c.cuts+c.starts+Array(stride(from:0.0,to:end,by:5))).sorted()
                var absTimes=[Int]()
                for (i,start) in boundaries.enumerated() {
                    let until=i+1<boundaries.count ? min(end,boundaries[i+1]-1e-7) : end
                    absTimes+=hints.scan(c.observations.observed(since:start,through:until),since:start,through:until).map{Int(($0.availableAt*30).rounded())}
                }
                alerts.append(Alerts(name:c.name,research:research.map{Int(($0.availableAt*30).rounded())},resetAtTrack:absTimes))
            }
            for hit in c.hits {
                for (name,offset) in [("Before",-3),("After, full history",9),("After, outgoing only",9)] {
                    let i=hit+offset
                    guard i>=0,i<c.frames else {continue}
                    let t=Double(i)/30, shot=c.cuts.last(where:{$0<=t}) ?? 0
                    var start=max(shot,c.starts.last(where:{$0<=t}) ?? shot)
                    if name=="After, outgoing only" {start=max(start,(Double(hit)/30).nextUp)}
                    let src=c.observations.rawForecastInput(at:t,sceneStart:shot,trackStart:start)
                    var pts=[ForecastPoint]()
                    if src.filter(\.isVisible).count>=2 {
                        pts=try await engine.compare(at:t,observations:src,sceneStart:shot,methods:[.transformer],allowEarlyHalf:true)[.transformer] ?? []
                    }
                    var knots=pts.map{RibbonKnot(time:$0.horizon,point:CGPoint(x:$0.x*1280,y:$0.y*720))}
                    if let mark=src.last,mark.isVisible,pts.count>1 {knots.insert(RibbonKnot(time:0,point:CGPoint(x:mark.x!*1280,y:mark.y!*720)),at:0)}
                    let runs=ForecastRibbon.runs(knots,schedule:[0]+BallForecaster.forecastHorizons).map(ForecastRibbon.samples)
                    for lead in [15,90] where hit+lead<c.frames {
                        let p=ForecastRibbon.position(at:Double(lead-offset)/30,in:runs)
                        rows.append(Row(name:c.name,part:c.part,condition:name,hit:hit,issue:i,target:hit+lead,xy:p.map{[$0.x/1280,$0.y/720]}))
                    }
                }
            }
        }
        try JSONEncoder().encode(Output(rows:rows,alerts:alerts)).write(to:URL(fileURLWithPath:a[4]),options:.atomic)
    }
}
