// Verify that recorded racket contacts gate real native forecasts, source marks and camera shots.
import AppKit
import Foundation

@main @MainActor enum CheckRacketHitTiming {
    static func main() async {
        do {try await run()} catch {FileHandle.standardError.write(Data((error.localizedDescription+"\n").utf8));exit(1)}
    }
    static func run() async throws {
        NSApplication.shared.setActivationPolicy(.prohibited)
        let s=Studio(resources:URL(fileURLWithPath:CommandLine.arguments[1]).appendingPathComponent("Contents/Resources"),rememberWorkspace:false)
        func wait(_ phase:String,_ ok:()->Bool) async throws {
            let end=ContinuousClock.now.advanced(by:.seconds(45))
            while !ok() {if ContinuousClock.now>end{throw StudioError("Timeout at "+phase+" "+String(s.time))};try await Task.sleep(for:.milliseconds(25))}
        }
        func seek(_ t:Double) async throws {
            s.seek(t);try await wait("seek"){!s.isSeeking && abs(s.time-t)<0.00011 && s.pausedFrameTime != nil && s.finishedScans(at:s.time)}
        }
        s.openShotDemo()
        try await wait("demo"){s.ready && !s.isSeeking && s.canCheckTogether && s.pausedFrameTime != nil}
        let original=s.points
        s.setForecastTiming(.afterHit)
        guard s.points.isEmpty && s.issuedCutoff==nil && s.predictedPose==nil && s.livePlayers.near.isEmpty else {throw StudioError("A prediction was issued before a racket mark.")}
        s.markRacketHit()
        guard let hit=s.recentRacketHit(at:s.time), abs(hit-(s.pausedFrameTime ?? -1))<1e-7, !s.allowsShotForecast(at:hit), s.points.isEmpty else {throw StudioError("Mark alone issued a forecast.")}
        try await seek(hit+0.035)
        guard s.points.isEmpty else { throw StudioError("Issued before enough outgoing observations.") }
        var issued:Double?
        for tick in 3...19 {
            try await seek(hit+Double(tick)/24)
            if s.points.contains(where:{$0.horizon==3}) {issued=s.issuedCutoff;break}
        }
        guard let at=issued, s.history.allSatisfy({$0.time<=at}), s.history.contains(where:{$0.time>hit}), s.history.contains(where:{$0.time<hit}), at-hit>=0.30-1e-7 else {throw StudioError("Missing incoming context, outgoing observations or a properly timed forecast.")}
        s.setComparison(true)
        try await wait("three models"){s.alternatives.count==3}
        guard s.alternatives.values.allSatisfy({$0.contains(where:{$0.horizon==3})}) else {throw StudioError("Lost a model.")}
        try await seek(hit-0.2)
        guard s.points.isEmpty && s.alternatives.isEmpty && s.recentRacketHit(at:s.time)==nil else {throw StudioError("Future mark affected an earlier frame.")}
        try await seek(hit+3.08)
        guard s.points.isEmpty && !s.allowsShotForecast(at:s.time) else {throw StudioError("Trigger outlived its shot window.")}
        s.setComparison(false);s.setForecastTiming(.continuous);try await seek(8.3)
        guard s.points==original else {throw StudioError("Continuous predictions changed.")}
        let item=s.clips.first(where:{$0.id != s.clip?.id})!
        s.setForecastTiming(.afterHit);s.select(item,openingAt:2)
        try await wait("new movie"){s.ready && !s.isSeeking && abs(s.time-2)<0.001}
        guard s.recentRacketHit(at:2)==nil && s.points.isEmpty else {throw StudioError("Mark leaked into another movie.")}
        print("Verified a user-marked frame at",hit,"and the first tested three-second output at",at,"for all three models. Pre-hit, future, expired and other-movie checks passed; continuous output unchanged.")
    }
}
