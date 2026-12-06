// Verify source-to-screen ball geometry and score the historical interpolation on real reviewed positions.
import CoreGraphics
import CryptoKit
import Foundation

@main enum CheckBallInterpolation {
    struct Sidecar: Decodable { let movieFile, videoSHA256: String; let width, height: Int; let cuts: [Double]; let observations: [BallObservation] }
    struct Scan: Decodable { let movieFile, movieSHA256: String; let cuts, trackStarts: [Double]; let observations: [BallObservation] }
    struct FlightFixture: Decodable { let movie, movieSHA256: String; let issued: Double; let observations: [BallObservation]; let positions: [[Double]] }
    struct Registration: Decodable { let sha256: String }
    struct Media: Decodable {
        struct Packet: Decodable { let pts_time: String }
        struct Stream: Decodable { let avg_frame_rate: String }
        let packets: [Packet], streams: [Stream]
    }
    struct Clip: Codable {
        let movie: String, frames, measuredRaw, rawMarkersMatchingMediaPTS, unsupportedJoinsRemoved: Int
        let reviewedVisible, reviewedTrials: Int
        let chordErrorSum, interpolatedErrorSum: Double
    }
    struct Errors: Codable { let count: Int; let mean, median, p90: Double }
    struct Report: Codable {
        let clips: [Clip]; let originalChords, interpolated: Errors
        let calibratedIssue, lastMeasurement, bounceLead, contactX, contactY, preIssueTrimPixels, centerToGroundPixels: Double
        let reboundSampleCount: Int, reboundDuration, projectedTurnDegrees: Double
        let detailPointsPerSourcePixel, detailReboundLength, videoReboundLengthAt960: Double
    }
    static func read<T: Decodable>(_ type: T.Type, _ file: URL) throws -> T {
        try JSONDecoder().decode(T.self, from: Data(contentsOf: file))
    }
    static func same(_ a: RibbonKnot, _ b: RibbonKnot) -> Bool { a.time == b.time && a.point == b.point }
    static func point(_ a: BallObservation) -> CGPoint { CGPoint(x:a.x!, y:a.y!) }
    static func distance(_ a: CGPoint, _ b: CGPoint, _ size: CGSize) -> Double {
        hypot((a.x-b.x)*size.width, (a.y-b.y)*size.height)
    }
    static func linear(_ a: RibbonKnot, _ b: RibbonKnot, at t: Double) -> CGPoint {
        let u = (t-a.time)/(b.time-a.time)
        return CGPoint(x:a.point.x+(b.point.x-a.point.x)*u, y:a.point.y+(b.point.y-a.point.y)*u)
    }
    static func at(_ t: Double, on a: [RibbonKnot]) -> CGPoint? {
        if let exact = a.first(where:{$0.time == t}) { return exact.point }
        guard let right = a.firstIndex(where:{$0.time > t}), right > 0 else { return nil }
        return linear(a[right-1], a[right], at:t)
    }
    static func summary(_ values: [Double]) -> Errors {
        let x = values.sorted()
        return .init(count:x.count, mean:x.reduce(0,+)/Double(x.count),
                     median:x[x.count/2], p90:x[Int(ceil(Double(x.count)*0.9))-1])
    }
    static func contracts() {
        func m(_ t:Double,_ x:Double?,_ y:Double?) -> BallObservation { .init(time:t,x:x,y:y) }
        let a = [m(0,0.1,0.3),m(0.1,0.24,0.2),m(0.2,0.25,0.25),m(0.3,0.28,0.4)]
        let t = BallDisplayTrail(a[...], through:0.24, source:.reviewed)
        let poisoned = BallDisplayTrail((Array(a.prefix(3))+[m(0.241,0.99,0.99)])[...],through:0.24,source:.reviewed)
        precondition(t.strokes.count == 1 && t.strokes[0].elementsEqual(poisoned.strokes[0],by:same))
        precondition(t.marks.count == 3 && t.strokes[0].last!.time == 0.2 && t.strokes[0].count > t.marks.count)
        for (k,row) in zip(t.marks,a) {
            precondition(k.time == row.time && k.point == point(row) && t.strokes[0].contains(where:{same($0,k)}))
        }
        for (left,right) in zip(t.marks,t.marks.dropFirst()) {
            for k in t.strokes[0] where (left.time...right.time).contains(k.time) {
                for axis in [\CGPoint.x,\CGPoint.y] {
                    let v=k.point[keyPath:axis], l=left.point[keyPath:axis], r=right.point[keyPath:axis]
                    precondition(v >= min(l,r)-1e-12 && v <= max(l,r)+1e-12)
                }
            }
        }
        let missing=a+[m(0.35,nil,nil),m(0.37,0.4,0.5),m(0.95,0.6,0.55),m(1,0.65,0.5)]
        let split=BallDisplayTrail(missing[...],through:1,source:.reviewed)
        precondition(split.strokes.count == 2 && split.strokes[0].last!.time == 0.3 && split.strokes[1].first!.time == 0.95)
        let postCut=BallDisplayTrail(missing.observed(since:0.28,through:1),through:1,source:.reviewed)
        precondition(postCut.marks.first!.time == 0.3 && postCut.strokes.allSatisfy{$0.first!.time >= 0.28})
        let fps=30.0, raw=[m(0,0.1,0.5),m(1/fps,0.2,0.4),m(3/fps,0.3,0.45),m(4/fps,0.4,0.5)]
        let broken=BallDisplayTrail(raw[...],through:1,source:.detector(frameInterval:1/fps))
        precondition(broken.strokes.count == 2)
        let rect=CGRect(x:24,y:17,width:1280,height:720)
        for k in t.strokes[0] {
            let top=BallDisplayTrail.pixel(k.point,in:rect,bottomLeft:false), low=BallDisplayTrail.pixel(k.point,in:rect,bottomLeft:true)
            precondition(abs(top.x-low.x) < 1e-10 && abs(top.y+low.y-2*rect.midY) < 1e-10)
        }
        let path=broken.path(in:rect,bottomLeft:true)
        var moves=0
        path.applyWithBlock { if $0.pointee.type == .moveToPoint { moves += 1 } }
        precondition(moves == 2)
    }
    static func main() throws {
        contracts()
        let args=CommandLine.arguments
        guard args.count == 6 else {
            throw NSError(domain:"Pass match directory, raw detection directory, ffprobe-JSON directory, court sidecar and numeric flight fixture.",code:1)
        }
        let matches=URL(fileURLWithPath:args[1]), raw=URL(fileURLWithPath:args[2]), probes=URL(fileURLWithPath:args[3])
        let directory=try FileManager.default.contentsOfDirectory(at: matches,includingPropertiesForKeys:nil)
        var clips: [Clip] = [], chord: [Double] = [], smooth: [Double] = []
        for sidecar in directory.filter({$0.lastPathComponent.hasSuffix(".roger.json")}).sorted(by:{$0.path < $1.path}) {
            let r=try read(Sidecar.self,sidecar)
            let movie=matches.appendingPathComponent(r.movieFile), stem=movie.deletingPathExtension().lastPathComponent
            let scan=try read(Scan.self, raw.appendingPathComponent(stem+".detections.json"))
            let media=try read(Media.self, probes.appendingPathComponent(stem+".json"))
            let hash=SHA256.hash(data:try Data(contentsOf:movie,options:.mappedIfSafe)).map{String(format:"%02x",$0)}.joined()
            precondition(hash == scan.movieSHA256 && hash == r.videoSHA256 && scan.movieFile == r.movieFile)
            let timestamps=Set(media.packets.compactMap{Double($0.pts_time)}.map{Int(($0*1e6).rounded())})
            let rate=media.streams[0].avg_frame_rate.split(separator:"/").map{Double($0)!}
            let interval=rate[1]/rate[0]
            let source=BallDisplayTrail.Source.detector(frameInterval:interval)
            let rows=scan.observations, starts=(scan.cuts+scan.trackStarts).sorted()
            var exact=0, broken=0
            for (i,row) in rows.enumerated() where row.isVisible {
                let pts=Int((row.time*1e6).rounded())
                if [-1,0,1].contains(where:{timestamps.contains(pts+$0)}) { exact+=1 }
                let start=starts.last(where:{$0<=row.time}) ?? 0
                let past=rows.observed(since:max(start,row.time-0.5),through:row.time)
                let geometry=BallDisplayTrail(past,through:row.time,source:source)
                precondition(geometry.marks.last?.time == row.time && geometry.marks.last?.point == point(row))
                if i>0, rows[i-1].time >= start {
                    let dt=row.time-rows[i-1].time
                    if dt>source.maximumGap+1e-9 && dt<=0.10 {
                        broken+=1
                        precondition(!geometry.strokes.contains(where:{$0.first!.time <= rows[i-1].time && $0.last!.time >= row.time}))
                    }
                }
            }
            // Hide one reviewed location. Issue just as its next marked neighbour arrives.
            // That arrival and earlier context are the only observations available to either method.
            let count=chord.count, size=CGSize(width:r.width,height:r.height), obs=r.observations
            for i in 1..<(obs.count-1) {
                let l=obs[i-1], m=obs[i], h=obs[i+1]
                guard l.isVisible, m.isVisible, h.isVisible, l.time<m.time, m.time<h.time,
                      h.time-l.time<=0.4+1e-9, !r.cuts.contains(where:{l.time < $0 && $0 <= h.time}) else { continue }
                let start=max(r.cuts.last(where:{$0<=h.time}) ?? 0,h.time-1-1e-5)
                let seen=Array(obs.observed(since:start,through:h.time).filter{$0.time != m.time}.suffix(8))
                let curve=BallDisplayTrail(seen[...],through:h.time,source:.reviewed)
                guard let run=curve.strokes.first(where:{$0.first!.time<=l.time && $0.last!.time>=h.time}), let q=at(m.time,on:run) else { continue }
                let p=linear(.init(time:l.time,point:point(l)),.init(time:h.time,point:point(h)),at:m.time)
                chord.append(distance(p,point(m),size)); smooth.append(distance(q,point(m),size))
            }
            clips.append(Clip(movie:r.movieFile,frames:media.packets.count,measuredRaw:rows.filter(\.isVisible).count,
                              rawMarkersMatchingMediaPTS:exact,unsupportedJoinsRemoved:broken,reviewedVisible:obs.filter(\.isVisible).count,
                              reviewedTrials:chord.count-count,chordErrorSum:chord[count...].reduce(0,+),interpolatedErrorSum:smooth[count...].reduce(0,+)))
        }
        precondition(clips.count == 10 && !smooth.isEmpty)
        let layout=URL(fileURLWithPath:args[4]), court=try read(CourtCorners.self,layout)
        let fixture=try read(FlightFixture.self,URL(fileURLWithPath:args[5])), rows=fixture.observations
        let registration=try read(Registration.self,layout)
        let match=try read(Sidecar.self,matches.appendingPathComponent(fixture.movie).deletingPathExtension().appendingPathExtension("roger.json"))
        precondition(registration.sha256 == fixture.movieSHA256 && match.videoSHA256 == fixture.movieSHA256 && fixture.issued == rows.last!.time)
        let points=fixture.positions.map{ForecastPoint(horizon:$0[0],x:$0[1],y:$0[2])}
        // Simulate when the exact same saved observation prefix is issued 12 ms after its last video frame.
        // Refit the actual single-camera shot at that cutoff. This exercise is not new contact ground truth.
        let last=rows.last!.time, issued=last+0.012
        guard let flight=CourtFlight.fit(observations:rows,issued:points,cutoff:issued,projection:CourtProjection(court,aspect:16.0/9)),
              let ground=flight.landing else { throw NSError(domain:"Saved flight failed to locate the ground.",code:2) }
        let trail=flight.remainingSamples(), first=trail.first!, end=trail.last!, size=CGSize(width:1920,height:1080)
        precondition(first.lead == 0 && first.point == flight.location(at:0) && end.lead == flight.duration-flight.age && end.point == flight.samples.last)
        precondition(trail.count > 1 && zip(trail,trail.dropFirst()).allSatisfy{$0.lead < $1.lead})
        let on=BallDisplayFlight(flight,showRebound:true), off=BallDisplayFlight(flight,showRebound:false)
        precondition(on.incoming.elementsEqual(off.incoming,by:same) && on.ground == ground && off.ground == ground)
        precondition(on.outgoing.count >= 2 && off.outgoing.isEmpty && off.reboundPath(in:CGRect(origin:.zero,size:size)).isEmpty)
        precondition(same(on.incoming.last!,on.outgoing.first!) && on.outgoing.last!.time <= end.lead+0.18)
        let early=on.incoming[on.incoming.count-2].point, tip=on.outgoing[1].point
        let before=SIMD2((end.point.x-early.x)*size.width,(end.point.y-early.y)*size.height)
        let after=SIMD2((tip.x-end.point.x)*size.width,(tip.y-end.point.y)*size.height)
        let dot=before.x*after.x+before.y*after.y
        let angle=acos(max(-1,min(1,dot/(hypot(before.x,before.y)*hypot(after.x,after.y)))))*180/Double.pi
        let dashed=on.reboundPath(in:CGRect(origin:.zero,size:size)).copy(dashingWithPhase:0,lengths:BallDisplayFlight.dashes)
        var dashCount=0
        dashed.applyWithBlock { if $0.pointee.type == .moveToPoint { dashCount+=1 } }
        precondition(angle > 1 && dashCount >= 2 && BallDisplayFlight.reboundWidth < 3)
        let viewSize=CGSize(width:260,height:BallBounceDetail.panelHeight)
        let detail=BallBounceDetail(flight,showRebound:true,sourceSize:size,viewSize:viewSize)!
        let detailOff=BallBounceDetail(flight,showRebound:false,sourceSize:size,viewSize:viewSize)!
        precondition(detail.incoming.elementsEqual(detailOff.incoming,by:same) && detail.ground == detailOff.ground && detailOff.outgoing.isEmpty)
        precondition(abs(detail.secondsBefore-0.12)<1e-9 && abs(detail.secondsAfter-0.18)<1e-9)
        precondition(detail.incoming.last!.point == detail.outgoing.first!.point && detail.incoming.first!.time >= 0)
        for q in detail.incoming+detail.outgoing {
            precondition(CGRect(origin:.zero,size:viewSize).insetBy(dx:12,dy:12).contains(q.point))
        }
        // Distances between three non-collinear points preserve one uniform camera scale.
        let box=size, src=[on.incoming.last!.point,on.outgoing.last!.point,on.ground!]
        let dst=[detail.incoming.last!.point,detail.outgoing.last!.point,detail.ground]
        for (a,b) in [(0,1),(1,2),(2,0)] {
            let ratio=hypot(dst[a].x-dst[b].x,dst[a].y-dst[b].y)/distance(src[a],src[b],box)
            precondition(abs(ratio-detail.pointsPerSourcePixel)<1e-8)
        }
        let length=zip(on.outgoing,on.outgoing.dropFirst()).map{distance($0.point,$1.point,size)}.reduce(0,+)
        precondition(detail.pointsPerSourcePixel >= 1)
        let fallback=CourtFlight.fit(observations:rows,issued:points,cutoff:issued,projection:nil)
        if let fallback {
            let noGround=BallDisplayFlight(fallback,showRebound:true)
            precondition(noGround.ground == nil && noGround.outgoing.isEmpty)
            precondition(BallBounceDetail(fallback,showRebound:true,sourceSize:size,viewSize:viewSize) == nil)
        }
        let result=Report(clips:clips,originalChords:summary(chord),interpolated:summary(smooth),
                          calibratedIssue:issued,lastMeasurement:last,bounceLead:end.lead,contactX:ground.x*1920,contactY:ground.y*1080,
                          preIssueTrimPixels:distance(flight.samples[0],first.point,size),centerToGroundPixels:distance(end.point,ground,size),
                          reboundSampleCount:on.outgoing.count, reboundDuration:on.outgoing.last!.time-end.lead, projectedTurnDegrees:angle,
                          detailPointsPerSourcePixel:detail.pointsPerSourcePixel,detailReboundLength:length*detail.pointsPerSourcePixel,
                          videoReboundLengthAt960:length/2)
        let e=JSONEncoder();e.outputFormatting=[.sortedKeys,.prettyPrinted]
        FileHandle.standardOutput.write(try e.encode(result))
        FileHandle.standardOutput.write(Data([10]))
    }
}
