// Verify that a held three-second forecast on each private ATP clip can be reviewed after a later strike.
import AppKit
import Foundation

@main @MainActor enum CheckLibraryHeldStrikes {
    struct Trial: Decodable { let name: String; let time: Double? }
    struct Result: Encodable { let clip: String; let issued: Double; let end: Double; let detected: [Double]; let endedAtCut: Bool }
    static func main() async throws {
        NSApplication.shared.setActivationPolicy(.prohibited)
        let args = CommandLine.arguments
        let resources = URL(fileURLWithPath: args[1]).appendingPathComponent("Contents/Resources")
        let studio = Studio(resources: resources,rememberWorkspace:false)
        let trials = try JSONDecoder().decode([Trial].self,from:Data(contentsOf:URL(fileURLWithPath:args[2])))
        func wait(_ phase: String,_ condition:()->Bool) async throws {
            let deadline=ContinuousClock.now.advanced(by:.seconds(22))
            while !condition() {
                if ContinuousClock.now>deadline {throw StudioError("Timeout "+phase+" at "+String(studio.time))}
                try await Task.sleep(for:.milliseconds(20))
            }
        }
        var results = [Result]()
        for trial in trials {
            guard let start=trial.time, let clip=studio.clips.first(where:{$0.url.deletingPathExtension().lastPathComponent==trial.name}) else {throw StudioError("Missing library case")}
            studio.select(clip,openingAt:start)
            try await wait("movie"){studio.ready && !studio.isSeeking && abs(studio.time-start)<0.001}
            studio.setUseReviewedMarks(false);studio.setPlayers(false);studio.setPlayerPoses(false)
            studio.setForecastTiming(.automatic);studio.lead=3;studio.showForecastEndpoint=true
            try await wait("issue"){studio.points.contains(where:{$0.horizon==3}) && studio.issuedCutoff.map{abs($0-start)<0.001}==true}
            studio.hold()
            guard let held=studio.frozen,studio.heldStrikes.isEmpty else {throw StudioError("Future contact appeared at issue")}
            studio.viewHeldSecond(3)
            try await wait("target"){!studio.isSeeking && studio.time>=start+3-0.0001 && studio.pausedFrameTime != nil && studio.finishedScans(at:studio.time)}
            if studio.frozen != nil {try await wait("detections"){studio.heldStrikeAnalysisFinished}}
            let found=studio.heldStrikes
            guard found.allSatisfy({$0.time>start && $0.time<=start+3 && $0.source == .detected}),
                  studio.frozen == nil || studio.frozen?.ball == held.ball else {throw StudioError("Invalid timeline")}
            results.append(Result(clip:trial.name,issued:start,end:studio.time,detected:found.map(\.time),endedAtCut:studio.frozen==nil))
        }
        guard results.count==10 && !NSApp.windows.contains(where:{$0.isVisible}) else {throw StudioError("Incomplete local replay")}
        let enc=JSONEncoder();enc.outputFormatting=[.prettyPrinted,.sortedKeys];try enc.encode(results).write(to:URL(fileURLWithPath:args[3]))
        print("Checked",results.count,"ATP holds;",results.filter{!$0.detected.isEmpty}.count,"showed a later detected strike.")
    }
}
