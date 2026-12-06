// Verify automatic ball, foot and body forecasts together on the local ATP library with all review marks off.
import AppKit
import Foundation

@main @MainActor enum CheckAutomaticPlayers {
    struct Track:Decodable { let observations:[BallObservation];let cuts,trackStarts:[Double];let duration:Double }
    struct Checked:Encodable {
        let name:String, suggestions:Int, tested:Int
        let ball:Bool, bothFeet:Bool, bothBodies:Bool, contact:Double?, time:Double?
    }
    static func main() async throws {
        NSApplication.shared.setActivationPolicy(.prohibited)
        let a=CommandLine.arguments, res=URL(fileURLWithPath:a[1]).appendingPathComponent("Contents/Resources")
        let s=Studio(resources:res,rememberWorkspace:false), classifier=try RacketHitHints(url:res.appendingPathComponent("LocalStudy/ContactTiming.bin"))
        func wait(_ phase:String,_ f:()->Bool) async throws {
            let deadline=ContinuousClock.now.advanced(by:.seconds(24))
            while !f() {if ContinuousClock.now>deadline {throw StudioError("Timeout "+phase+" "+String(s.time))};try await Task.sleep(for:.milliseconds(15))}
        }
        func seek(_ t:Double) async throws {
            s.seek(t);try await wait("raw scans and decision") {!s.isSeeking && abs(s.time-t)<0.00011 && s.pausedFrameTime != nil && s.finishedScans(at:s.time) && s.timingAnalysisFinished}
        }
        var checked=[Checked]()
        for clip in s.clips.sorted(by:{$0.url.path<$1.url.path}) {
            let name=clip.url.deletingPathExtension().lastPathComponent
            let track=try JSONDecoder().decode(Track.self,from:Data(contentsOf:URL(fileURLWithPath:a[2]).appendingPathComponent(name+".detections.json")))
            let bounds=Set([0.0,track.duration]+track.cuts+track.trackStarts+Array(stride(from:0.0,to:track.duration,by:5))).sorted()
            var events=[(RacketHitHint,Double)]()
            for (lo,hi) in zip(bounds,bounds.dropFirst()) {
                let end=hi-1e-7
                for h in classifier.scan(track.observations.observed(since:lo,through:end),since:lo,through:end,agreement:true) {events.append((h,hi))}
            }
            s.select(clip,openingAt:0);try await wait("load"){s.ready && !s.isSeeking && s.clip?.id==clip.id}
            s.setUseReviewedMarks(false);s.setForecastTiming(.automatic);s.setPlayers(true);s.setPlayerPoses(true)
            s.poseLead=3;s.figureMode = .predicted;s.showForecastEndpoint=true;s.lead=3
            try await seek(0)
            guard s.points.isEmpty && s.predictedPose==nil && s.livePlayers.near.isEmpty && s.livePlayers.far.isEmpty else {throw StudioError("Future player or ball forecast before any strike.")}
            var ball=false,feet=false,bodies=false,n=0,observed:Double?,moment:Double?
            // First four usable suggestions after the first three seconds, in time order.
            for (h,end) in events where h.contact>=3 && h.contact+0.65<end && n<4 {
                n+=1
                let at=h.contact+0.60
                try await seek(at)
                guard let contact=s.timedContact(at:at),abs(contact-h.contact)<1e-6 else {continue}
                if s.allowsShotForecast(at:at),s.playerPoseFrame(at:at) != nil {
                    let deadline=ContinuousClock.now.advanced(by:.milliseconds(350))
                    while s.predictedPose==nil && ContinuousClock.now<deadline {try await Task.sleep(for:.milliseconds(10))}
                }
                let hasBall=s.points.contains(where:{$0.horizon==3})
                let hasFeet=s.livePlayers.near.last?.horizon==3 && s.livePlayers.far.last?.horizon==3
                let hasBodies=s.predictedPose?.nearPose != nil && s.predictedPose?.farPose != nil
                if observed==nil || [hasBall,hasFeet,hasBodies].filter({$0}).count > [ball,feet,bodies].filter({$0}).count {
                    ball=hasBall;feet=hasFeet;bodies=hasBodies;observed=contact;moment=at
                }
                if ball && feet && bodies {break}
            }
            checked.append(Checked(name:name,suggestions:events.count,tested:n,ball:ball,bothFeet:feet,bothBodies:bodies,contact:observed,time:moment))
        }
        guard checked.count==10 && s.racketHits.isEmpty && !NSApp.windows.contains(where:{$0.isVisible}) else {throw StudioError("Incomplete raw replay.")}
        let enc=JSONEncoder();enc.outputFormatting=[.prettyPrinted,.sortedKeys];try enc.encode(checked).write(to:URL(fileURLWithPath:a[3]))
        print("Local clips",checked.count,"offering at least one jointly visible ball, both foot trails and both predicted bodies",checked.filter{$0.ball && $0.bothFeet && $0.bothBodies}.count)
    }
}
