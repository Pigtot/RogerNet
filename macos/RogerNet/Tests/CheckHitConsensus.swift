// Replay every held-out decision and exercise the hands-free setting on real decoded match movies.
import AppKit
import Foundation

@main @MainActor enum CheckHitConsensus {
    struct Clip: Decodable {
        let group, name: String
        let frames: Int
        let movie: String?
        let observations: [BallObservation]
        let starts: [Int]
        let expected: [[Int]]
    }
    struct MovieResult: Encodable {
        let name: String, inspected: Int, automaticContact: Double, firstForecast: Double?
    }
    struct Report: Encodable {
        let cases: Int, decisions: Int, clips: [MovieResult], live: String
        let medianScanMS, p95ScanMS: Double
    }
    static func main() async {
        do { try await run() } catch { FileHandle.standardError.write(Data((error.localizedDescription+"\n").utf8)); exit(1) }
    }
    static func run() async throws {
        NSApplication.shared.setActivationPolicy(.prohibited)
        let a=CommandLine.arguments
        let res=URL(fileURLWithPath:a[1]).appendingPathComponent("Contents/Resources")
        let frozen=try RacketHitHints(url:res.appendingPathComponent("LocalStudy/ContactTiming.bin"))
        let clips=try JSONDecoder().decode([Clip].self,from:Data(contentsOf:URL(fileURLWithPath:a[2])))
        var matched=0, scanMS=[Double]()
        for c in clips {
            var found=[[Int]]()
            for (lo,hi) in zip(c.starts,c.starts.dropFirst()) where hi>lo {
                let start=Double(lo)/30, end=Double(hi-1)/30
                let marks=c.observations.observed(since:start-1e-8,through:end+1e-8)
                let then=ProcessInfo.processInfo.systemUptime
                let hints=frozen.scan(marks,since:start,through:end,agreement:true)
                let ms=(ProcessInfo.processInfo.systemUptime-then)*1000
                if c.movie != nil {scanMS.append(ms)}
                found += hints.map { [Int(round($0.availableAt*30)),Int(round($0.contact*30))] }
            }
            guard found==c.expected else {throw StudioError("Native parity failed on "+c.group+" "+c.name+" found "+String(describing:found)+" wanted "+String(describing:c.expected))}
            matched+=found.count
        }
        print("Native contact and decision frames matched across",clips.count,"cases and",matched,"decisions.")
        let s=Studio(resources:res,rememberWorkspace:false)
        func wait(_ phase:String, _ ok:()->Bool) async throws {
            let limit=ContinuousClock.now.advanced(by:.seconds(18))
            while !ok() {if ContinuousClock.now>limit {throw StudioError("Timeout at "+phase+" current "+String(s.time)+" / "+s.shotTimingExplanation)};try await Task.sleep(for:.milliseconds(15))}
        }
        func seek(_ time:Double) async throws {
            s.seek(time)
            try await wait("seek") { !s.isSeeking && abs(s.time-time)<0.00011 && s.pausedFrameTime != nil && s.finishedScans(at:s.time) }
        }
        var detail=[MovieResult](),live=""
        for c in clips where c.movie != nil && !c.expected.isEmpty {
            s.open(urls:[URL(fileURLWithPath:c.movie!)])
            try await wait("import "+c.name) { s.ready && !s.isSeeking && s.clip?.url.path==c.movie }
            s.setPlayers(false);s.setPlayerPoses(false);s.setForecastTiming(.continuous)
            s.setTracking(false);s.setForecastTiming(.automatic)
            s.showForecastEndpoint=true;s.lead=3
            guard s.forecastTiming == .automatic && s.offersHitHints else {throw StudioError("Hands-free timing did not configure video tracking.")}
            let pair=c.expected.first!,t=Double(pair[0])/30,hit=Double(pair[1])/30
            try await seek(max(0,t-1/30.0))
            guard s.points.isEmpty && s.timedContact(at:s.time)==nil else {throw StudioError("A future second vote was visible.")}
            try await seek(t)
            try await wait("detected "+c.name) { s.timedContact(at:s.time).map{abs($0-hit)<1e-5}==true }
            guard s.points.isEmpty && s.recentRacketHit(at:s.time)==nil else {throw StudioError("Automatic contact marked the movie or issued too soon.")}
            var first:Double?
            for f in (max(pair[0]+1,pair[1]+9))..<min(c.frames,pair[1]+28) {
                // The outgoing ball must stay in the same track and camera shot.
                if c.starts.contains(where:{$0>pair[1] && $0<=f}) {break}
                try await seek(Double(f)/30)
                try await wait("score after seeking") {s.timingAnalysisFinished}
                if s.points.contains(where:{$0.horizon==3}) {first=s.issuedCutoff;break}
            }
            if let at=first {
                guard at-hit>=0.30-1e-7 && s.history.allSatisfy({$0.time<=at}) && s.racketHits.isEmpty else {throw StudioError("Wrong automatic forecast clock.")}
                if live.isEmpty {
                    s.setComparison(true);try await wait("three forecasters") {s.alternatives.count==3}
                    guard s.alternatives.values.allSatisfy({$0.contains(where:{$0.horizon==3})}) else {throw StudioError("Missing model in hands-free timing.")}
                    s.setComparison(false)
                    try await seek(max(0,t-0.25))
                    s.togglePlayback()
                    try await wait("continuous hands-free issuance "+c.name) {s.isPlaying && s.points.contains(where:{$0.horizon==3}) && s.issuedCutoff.map{$0>=hit+0.30-1e-7}==true}
                    s.pause();live=c.name
                }
            }
            try await seek(max(0,t-1/30.0));try await wait("rewind settled") {s.timingAnalysisFinished}
            guard s.timedContact(at:s.time)==nil && s.points.isEmpty && s.alternatives.isEmpty else {throw StudioError("Future contact remained after rewinding.")}
            detail.append(MovieResult(name:c.name,inspected:pair[0],automaticContact:hit,firstForecast:first))
        }
        guard !live.isEmpty,detail.count==12,!NSApp.windows.contains(where:{$0.isVisible}) else {throw StudioError("Incomplete headless verification.")}
        scanMS.sort()
        let r=Report(cases:clips.count,decisions:matched,clips:detail,live:live,medianScanMS:scanMS[scanMS.count/2],p95ScanMS:scanMS[Int(Double(scanMS.count-1)*0.95)])
        let enc=JSONEncoder();enc.outputFormatting=[.prettyPrinted,.sortedKeys];try enc.encode(r).write(to:URL(fileURLWithPath:a[3]))
        print("Hands-free timing checked on",detail.count,"original movies. First detected strike yielded a three-second forecast on",detail.compactMap(\.firstForecast).count,"movies. Uninterrupted playback and three models passed on",live)
    }
}
