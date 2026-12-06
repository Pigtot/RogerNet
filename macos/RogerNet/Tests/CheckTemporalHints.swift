// Exercise candidate timing, explicit confirmation and post-contact prediction on four real research movies.
import AppKit
import Foundation

@main @MainActor enum CheckTemporalHints {
    struct Ref:Decodable {let name,movie:String;let hits:[Int]}
    struct Event:Decodable {let name:String;let resetAtTrack:[Int]}
    struct Output:Decodable {let alerts:[Event]}
    struct Result:Encodable {let movie:String;let reference,available,suggested,reviewed,confirmed:Double;let issue:Double?}
    static func main() async {
        do {try await run()} catch {FileHandle.standardError.write(Data((error.localizedDescription+"\n").utf8));exit(1)}
    }
    static func run() async throws {
        NSApplication.shared.setActivationPolicy(.prohibited)
        let a=CommandLine.arguments
        let studio=Studio(resources:URL(fileURLWithPath:a[1]).appendingPathComponent("Contents/Resources"),rememberWorkspace:false)
        let refs=try JSONDecoder().decode([Ref].self,from:Data(contentsOf:URL(fileURLWithPath:a[2])))
        let events=try JSONDecoder().decode(Output.self,from:Data(contentsOf:URL(fileURLWithPath:a[3]))).alerts
        func wait(_ phase:String,_ f:()->Bool) async throws {
            let deadline=ContinuousClock.now.advanced(by:.seconds(30))
            while !f() {
                if ContinuousClock.now>deadline {throw StudioError("Timeout "+phase+" at "+String(studio.time)+", "+String(describing:studio.error))}
                try await Task.sleep(for:.milliseconds(25))
            }
        }
        func seek(_ t:Double) async throws {
            studio.seek(t);try await wait("seek") { !studio.isSeeking && abs(studio.time-t)<0.0001 && studio.pausedFrameTime != nil && studio.finishedScans(at:studio.time)}
        }
        var reports=[Result]()
        for r in refs {
            let ev=events.first(where:{$0.name==r.name})!
            let pair=ev.resetAtTrack.lazy.compactMap { t in r.hits.first(where:{h in t>h && t-h<=6 && abs(t-4-h)<=2}).map{(t,$0)} }.first(where:{$0.1>=30})
            guard let (t,h)=pair else{throw StudioError("No later positive to verify in "+r.name)}
            studio.open(urls:[URL(fileURLWithPath:r.movie)])
            try await wait("import "+r.name) {studio.ready && studio.clip?.url.path==r.movie && !studio.isSeeking}
            studio.setTracking(false);studio.setPlayers(false);studio.setPlayerPoses(false);studio.setForecastTiming(.afterHit)
            guard studio.canUseMotionHints && !studio.offersHitHints else {throw StudioError("Missing motion hint control.")}
            studio.enableMotionHints()
            guard studio.offersHitHints else {throw StudioError("Motion hint control failed to start video tracking.")}
            studio.showForecastEndpoint=true;studio.lead=3
            if reports.isEmpty {
                try await seek(Double(h-10)/30)
                studio.togglePlayback()
                try await wait("live motion hint") {
                    studio.isPlaying && studio.visibleHitHint.map { abs($0.availableAt-Double(t)/30)<0.001 } == true
                }
                guard studio.points.isEmpty, studio.visibleHitHint!.availableAt<=studio.time else {throw StudioError("Live inference used a future or unconfirmed contact.")}
                studio.reviewHitHint()
                try await wait("review during playback") { !studio.isPlaying && !studio.isSeeking && studio.pausedFrameTime.map{abs($0-Double(t-4)/30)<0.0001}==true }
            }
            try await seek(Double(t+1)/30)
            try await wait("hint "+r.name) {studio.visibleHitHint != nil}
            guard let hint=studio.visibleHitHint, abs(hint.availableAt-Double(t)/30)<0.001, hint.availableAt<=studio.time,
                  studio.points.isEmpty,studio.recentRacketHit(at:studio.time)==nil else {throw StudioError("Hint issued a forecast or had the wrong timestamp.")}
            studio.reviewHitHint()
            try await wait("review") { !studio.isSeeking && studio.pausedFrameTime.map{abs($0-hint.contact)<0.0001}==true }
            let reviewed=studio.pausedFrameTime!
            guard studio.points.isEmpty && studio.recentRacketHit(at:studio.time)==nil else {throw StudioError("Review silently marked a hit.")}
            try await seek(Double(h)/30)
            studio.markRacketHit()
            guard let verified=studio.recentRacketHit(at:Double(h)/30+0.00001), studio.points.isEmpty else {throw StudioError("No exact manual confirmation.")}
            var issued:Double?
            for delta in [9,12,16,20] where Double(h+delta)/30<studio.duration {
                try await seek(Double(h+delta)/30)
                if studio.points.contains(where:{$0.horizon==3}) {issued=studio.issuedCutoff;break}
            }
            if let issued, issued-verified < 0.30-1e-7 || !studio.history.allSatisfy({$0.time<=issued}) {
                throw StudioError("Incorrect forecast delay or a future ball input.")
            }
            try await seek(max(0,Double(h-3)/30))
            guard studio.points.isEmpty && studio.visibleHitHint.map({$0.availableAt<=studio.time}) != false else {throw StudioError("Future evidence leaked after rewind.")}
            reports.append(Result(movie:r.name,reference:Double(h)/30,available:hint.availableAt,suggested:hint.contact,reviewed:reviewed,confirmed:verified,issue:issued))
        }
        guard reports.count==4 && reports.allSatisfy({$0.issue != nil}) && !NSApp.windows.contains(where:{$0.isVisible}) else {throw StudioError("Incomplete silent replay.")}
        let enc=JSONEncoder();enc.outputFormatting=[.prettyPrinted,.sortedKeys];try enc.encode(reports).write(to:URL(fileURLWithPath:a[4]))
        print("Four native hint reviews and confirmations passed;",reports.compactMap(\.issue).count,"three-second forecasts issued.")
    }
}
