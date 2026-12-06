// Research replay of alternative first contacts. No bounce annotations enter this executable.
import Foundation
import simd

@main enum ReplayContactCandidates {
    typealias V = SIMD2<Double>
    struct Run: Decodable {
        let key: String
        let court: CourtCorners?
        let marks: [BallObservation]
        let ticks: [Int]
        let issueTime, sceneStart, trackStart: Double?
        let pathIndex: Int?
    }
    struct Row: Encodable {
        let key: String
        let tick: Int
        var withheld: String? = nil
        let base: [Double] // Native center x/y, lead, floor x/y in normalized coordinates.
        var nativeTrace: [[Double]]? = nil
        var researchTrace: [[Double]]? = nil
        let paths: [[Double]] // Center x/y, lead, RMS error (1280x720 px), height, lift, drag rate, floor x/y.
    }

    // A constant effective drag rate permits an exact forward and backward solution.
    // This brackets the effect of air resistance without claiming to measure spin.
    static func coefficients(_ time: Double, _ drag: Double) -> (Double, Double) {
        if drag == 0 { return (time, -4.905 * time * time) }
        let travel = -expm1(-drag*time)/drag
        return (travel, -9.81*(time-travel)/drag)
    }

    // A racket strike can reverse the ball within an otherwise continuous picture.
    // Compare slopes in pixel space. Single noisy marks cannot form the recent segment.
    static func recentMotion(_ marks: [(Double,V)]) -> [(Double,V)] {
        guard marks.count >= 6 else { return marks }
        let scale = V(1280,720)
        func line(_ part: ArraySlice<(Double,V)>) -> (V, Double) {
            let n = Double(part.count), t0 = part.reduce(0.0) { $0+$1.0 }/n
            let xy = part.reduce(V.zero) { $0 + $1.1*scale }/n
            var cov = V.zero, varT = 0.0
            for (t,p) in part { cov += (p*scale-xy)*(t-t0); varT += (t-t0)*(t-t0) }
            let v = cov/max(1e-12,varT)
            return (v, part.reduce(0.0) { $0 + simd_length_squared($1.1*scale-xy-v*($1.0-t0)) })
        }
        let total = line(marks[...]).1
        var best = total, keep = marks.count
        for j in 4...(marks.count-2) {
            let a = line(marks[..<j]), b = line(marks[j...])
            let error = a.1 + b.1
            // Smooth perspective acceleration can bend a long flight slightly.
            // Require evidence for an abrupt change above an image-noise allowance.
            guard simd_length(a.0-b.0) > 160, total-error > 90,
                  error < 0.25*total, a.1/Double(j)<20, error < best else { continue }
            best = error
            keep = j
        }
        return Array(marks.prefix(keep))
    }

    static func paths(_ rows: [BallObservation], at time: Double, camera: CourtProjection, turns: Bool) -> [[Double]] {
        let rows = rows.prefix { $0.time <= time }
        guard let last = rows.last, last.isVisible, let x = last.x, let y = last.y else { return [] }
        let age = time-last.time
        guard age >= 0, age <= 0.18 else { return [] }
        var marks = [(Double,V)](), previous = last.time
        for r in rows.reversed() {
            guard previous - r.time <= 0.101, last.time - r.time <= 0.37 else { break }
            if r.isVisible, let a = r.x, let b = r.y {
                marks.append((r.time-last.time,V(a,b)))
                previous = r.time
            }
        }
        if turns { marks = recentMotion(marks) }
        guard marks.count >= 4, let first = marks.last, first.0 < -0.085 else { return [] }
        let anchor = V(x,y), scale = V(1280,720), radius = FlightDynamics.radius
        var best = Array(repeating: (cost: Double.infinity, path: [Double]()), count: 25)
        for drag in [0.0, 0.40] {
            let basis = marks.map { coefficients($0.0,drag) }
            let denom = basis.reduce(0.0) { $0 + $1.0*$1.0 }
            for height in [0.16,0.32,0.55,0.8,1.1,1.45,1.85,2.3,2.85,3.5,4.3,5.25] {
                guard let start = camera.court(anchor,height:height), abs(start.x)<12, abs(start.y)<20 else { continue }
                for j in best.indices {
                    let lead = 0.06 + Double(j)*0.045, duration = lead+age
                    let (endF,endG)=coefficients(duration,drag)
                    let lift = (radius-height-endG)/endF
                    guard abs(lift)<17 else { continue }
                    var speed=V.zero, valid=true
                    for (m,fg) in zip(marks,basis) {
                        let z=height+lift*fg.0+fg.1
                        guard z>=radius-0.001, let floor=camera.court(m.1,height:z) else { valid=false; break }
                        speed += (floor-start)*fg.0
                    }
                    guard valid else { continue }
                    speed /= denom
                    let end=start+speed*endF, pace=simd_length(speed)
                    guard (1.5...65).contains(pace), abs(end.x)<9.5, abs(end.y)<18 else { continue }
                    if start.y*end.y<0 {
                        let travel = -start.y/speed.y
                        let at = drag==0 ? travel : -log1p(-drag*travel)/drag
                        let (f,g)=coefficients(at,drag)
                        guard height+lift*f+g >= 0.914+radius else { continue }
                    }
                    var sum=0.0
                    for (m,fg) in zip(marks,basis) {
                        let p=start+speed*fg.0
                        guard let xy=camera.image(SIMD3(p.x,p.y,height+lift*fg.0+fg.1)) else {valid=false;break}
                        sum += simd_length_squared((xy-m.1)*scale)
                    }
                    guard valid else { continue }
                    let ms=sum/Double(marks.count)
                    guard ms<=100 else { continue }
                    let cost=ms + 1.5*pow(height-1.45,2) + 0.035*lift*lift
                    guard cost < best[j].cost,
                          let xy=camera.image(SIMD3(end.x,end.y,radius)),
                          let floor=camera.image(SIMD3(end.x,end.y,0)) else { continue }
                    best[j]=(cost,[xy.x,xy.y,lead,sqrt(ms),height,lift,drag,floor.x,floor.y])
                }
            }
        }
        return best.compactMap { $0.path.isEmpty ? nil : $0.path }
    }

    static func trajectory(_ path: [Double], latest: BallObservation, at time: Double, camera: CourtProjection) -> [[Double]]? {
        guard let x=latest.x, let y=latest.y,
              let start=camera.court(V(x,y),height:path[4]),
              let end=camera.court(V(path[7],path[8]),height:0) else {return nil}
        let age=time-latest.time, full=age+path[2]
        let speed=(end-start)/coefficients(full,path[6]).0
        return (0...32).compactMap { i in
            let lead=path[2]*Double(i)/32
            let (f,g)=coefficients(age+lead,path[6])
            let ground=start+speed*f
            guard let q=camera.image(SIMD3(ground.x,ground.y,path[4]+path[5]*f+g)) else {return nil}
            return [lead,q.x,q.y]
        }
    }

    static func verify() throws {
        struct Invalid: Error {}
        let corners = CourtCorners(corners:[.init(x:0.33,y:0.32),.init(x:0.68,y:0.32),
                                             .init(x:0.12,y:0.82),.init(x:0.87,y:0.82)],serviceLines:true)
        guard let cam=CourtProjection(corners,aspect:16.0/9) else {throw Invalid()}
        for k in [0.0,0.4] {
            let total=0.42, h=1.45, gravity=coefficients(total,k)
            let lift=(FlightDynamics.radius-h-gravity.1)/gravity.0
            let obs=(0...9).map { i -> BallObservation in
                let t=Double(i-9)/30, fg=coefficients(t,k)
                let xy=cam.image(SIMD3(1+fg.0,-3+fg.0*12,h+lift*fg.0+fg.1))!
                return .init(time:t+0.3,x:xy.x,y:xy.y)
            }
            let options=paths(obs,at:0.3,camera:cam,turns:true)
            guard !options.isEmpty, options==paths(obs+[.init(time:0.34,x:0.95,y:0.1)],at:0.3,camera:cam,turns:true) else { throw Invalid() }
            for path in options {
                guard let tr=trajectory(path,latest:obs.last!,at:0.3,camera:cam), tr.count==33,
                      let last=tr.last, abs(last[1]-path[0])+abs(last[2]-path[1])<1e-8 else {throw Invalid()}
                let fg=coefficients(path[2],path[6])
                guard abs(path[4]+path[5]*fg.0+fg.1-FlightDynamics.radius)<1e-8 else {throw Invalid()}
            }
        }
        let straight=(0..<12).map { i -> (Double,V) in
            let t=Double(-i)/30; return (t,V(0.5+t*0.4,0.5+t*0.3))
        }
        let reversal=straight.enumerated().map { (i,row) -> (Double,V) in
            let displacement=max(0,-row.0-5.0/30)
            return (row.0,row.1+V(1.1*displacement,-0.6*displacement))
        }
        guard recentMotion(straight).count==12, (5...7).contains(recentMotion(reversal).count) else {throw Invalid()}
        print("Known flights, descending ground contact, path reconstruction, future exclusion and motion-change checks passed.")
    }

    static func main() async throws {
        let a=CommandLine.arguments
        if a.count==2 && a[1]=="--self-test" { try verify(); return }
        guard a.count==4 || (a.count==5 && a[4]=="--turns") else { throw CocoaError(.fileReadInvalidFileName) }
        let res=URL(fileURLWithPath:a[1]), runs=try JSONDecoder().decode([Run].self,from:Data(contentsOf:URL(fileURLWithPath:a[2])))
        let model=try BallForecaster(modelURL:res.appendingPathComponent("LongForecast.mlmodelc"))
        let half=try HalfSecondForecaster(modelURL:res.appendingPathComponent("HalfSecondForecast.mlmodelc"))
        let engine=ModelComparisonEngine(models:[.transformer:model],specialist:half)
        var out=[Row]()
        for r in runs {
            guard let layout=r.court, let cam=CourtProjection(layout,aspect:1280.0/720) else {continue}
            for i in r.ticks {
                let t=r.issueTime ?? r.marks[i].time
                let scene=r.sceneStart ?? 0, start=r.trackStart ?? scene
                let input=r.marks.rawForecastInput(at:t,sceneStart:scene,trackStart:start)
                func withheld(_ reason: String) {
                    if r.issueTime != nil { out.append(Row(key:r.key,tick:i,withheld:reason,base:[],paths:[])) }
                }
                guard input.filter(\.isVisible).count>=2 else {withheld("too_little_spaced_ball_history");continue}
                let forecast=try await engine.compare(at:t,observations:input,sceneStart:scene,methods:[.transformer],allowEarlyHalf:true)[.transformer] ?? []
                guard !forecast.isEmpty else {withheld("no_learned_ball_endpoint");continue}
                let obs=Array(r.marks.observed(since:max(start,t-0.8),through:t))
                guard let f=CourtFlight.fit(observations:obs,issued:forecast,cutoff:t,projection:cam),
                      let ground=f.landing, let xy=f.location(at:f.remaining) else {
                    if let latest=obs.last, !latest.isVisible { withheld("latest_observation_missing") }
                    else if obs.last.map({t-$0.time>0.18}) ?? true {withheld("no_recent_ball")}
                    else {withheld("no_accepted_ground_contact")}
                    continue
                }
                let options=paths(obs,at:t,camera:cam,turns:a.count==5)
                var row=Row(key:r.key,tick:i,base:[xy.x,xy.y,f.remaining,ground.x,ground.y],paths:options)
                if let j=r.pathIndex {
                    row.nativeTrace = f.remainingSamples().map { [$0.lead,$0.point.x,$0.point.y] }
                    if j == -1 {row.researchTrace=row.nativeTrace}
                    else if options.indices.contains(j), let latest=obs.last {
                        row.researchTrace=trajectory(options[j],latest:latest,at:t,camera:cam)
                    }
                }
                out.append(row)
            }
        }
        try JSONEncoder().encode(out).write(to:URL(fileURLWithPath:a[3]),options:.atomic)
    }
}
