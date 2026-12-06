// Check that held-strike buttons use only the displayed movie prefix and preserve the original forecast.
import AppKit
import SwiftUI

@main @MainActor enum CheckHeldStrikes {
    struct Case: Decodable {let group, name: String; let movie: String?; let frames: Int; let expected: [[Int]]}
    struct Results: Decodable {
        struct Issue: Decodable {let name: String; let issue: Int?; let targets: [String: Target]}
        struct Target: Decodable {let frame: Int}
        let rows: [Issue]
    }
    struct Checked: Encodable {let name: String; let issue, target: Int; let contacts: [Int]}
    static func main() async throws {
        NSApplication.shared.setActivationPolicy(.prohibited)
        let args = CommandLine.arguments
        let resources = URL(fileURLWithPath: args[1]).appendingPathComponent("Contents/Resources")
        let studio = Studio(resources: resources, rememberWorkspace: false)
        let cases = try JSONDecoder().decode([Case].self, from: Data(contentsOf: URL(fileURLWithPath: args[2])))
        let trials = try JSONDecoder().decode(Results.self, from: Data(contentsOf: URL(fileURLWithPath: args[3]))).rows
        func wait(_ phase: String, _ condition: () -> Bool) async throws {
            let limit = ContinuousClock.now.advanced(by: .seconds(20))
            while !condition() {
                if ContinuousClock.now > limit {throw StudioError("Timeout in " + phase + " at " + String(studio.time))}
                try await Task.sleep(for: .milliseconds(15))
            }
        }
        func seek(frame: Int) async throws {
            let t = Double(frame)/30
            studio.seek(t)
            try await wait("seek") { !studio.isSeeking && abs(studio.time-t)<0.0001 &&
                studio.pausedFrameTime.map {abs($0-t)<0.0001} == true && studio.finishedScans(at: t) }
        }
        var checks=[Checked](), pressed=false, checkedManual=false
        for item in cases where item.movie != nil {
            let issues = trials.filter {$0.name == item.name && $0.targets["three"] != nil}
            guard !issues.isEmpty else {continue}
            studio.open(urls:[URL(fileURLWithPath:item.movie!)])
            try await wait("import") {studio.ready && studio.clip?.url.path == item.movie && !studio.isSeeking}
            studio.setPlayers(false); studio.setPlayerPoses(false); studio.setForecastTiming(.automatic)
            studio.lead=3; studio.showForecastEndpoint=true
            for row in issues {
                let first=row.issue!, last=row.targets["three"]!.frame
                if studio.frozen != nil {studio.hold()}
                try await seek(frame:first)
                try await wait("automatic forecast") {studio.points.contains(where:{$0.horizon == 3}) && studio.issuedCutoff.map{abs($0-Double(first)/30)<1e-6} == true}
                studio.hold()
                guard let held=studio.frozen, studio.heldStrikes.isEmpty else {throw StudioError("Evidence from after issue was shown early.")}
                try await seek(frame:last)
                try await wait("review evidence") {studio.heldStrikeAnalysisFinished}
                let later = item.expected.filter {$0[1] > first && $0[0] <= last}
                let shown = studio.heldStrikes.map{Int(round($0.time*30))}
                guard shown == later.map({$0[1]}), studio.heldStrikes.allSatisfy({$0.source == .detected}),
                      studio.frozen?.ball == held.ball else {throw StudioError("Wrong held events on "+item.name+" at "+String(first)+" saw "+String(describing:shown)+" expected "+String(describing:later))}
                checks.append(Checked(name:item.name,issue:first,target:last,contacts:shown))
                if !pressed,let strike=studio.heldStrikes.first,let reference=later.first {
                    let inspector=NSHostingView(rootView:ForecastInspector(studio:studio))
                    inspector.frame=NSRect(x:0,y:0,width:380,height:2200)
                    func button(in v:NSView)->NSButton? {
                        if let b=v as? NSButton,b.title==strike.title(since:held.at) {return b}
                        for child in v.subviews {if let found=button(in:child){return found}}
                        return nil
                    }
                    try await wait("native strike button") {inspector.layoutSubtreeIfNeeded();return button(in:inspector) != nil}
                    let control=button(in:inspector)!
                    guard control.accessibilityLabel()?.contains("after forecast") == true else {throw StudioError("Missing spoken time.")}
                    guard control.accessibilityPerformPress() else {throw StudioError("Button refused press.")}
                    try await wait("contact frame") {!studio.isSeeking && studio.pausedFrameTime.map{abs($0-strike.time)<1e-6} == true}
                    guard studio.heldStrikes.isEmpty && studio.frozen?.ball == held.ball else {throw StudioError("Contact shown before the detector could know it.")}
                    try await seek(frame:reference[0]); try await wait("decision frame"){studio.heldStrikeAnalysisFinished}
                    guard studio.heldStrikes.first?.time == strike.time else {throw StudioError("Missing contact at its first known frame.")}
                    pressed=true
                }
                if !checkedManual, let reference=later.first {
                    studio.hold(); try await seek(frame:reference[1]); studio.markRacketHit()
                    try await seek(frame:first-9); studio.markRacketHit()
                    try await seek(frame:first)
                    try await wait("manual forecast") {studio.points.contains(where:{$0.horizon==3})}
                    studio.hold(); let manualPath=studio.frozen?.ball
                    try await seek(frame:last);try await wait("manual return"){studio.heldStrikeAnalysisFinished}
                    let matching=studio.heldStrikes.filter{abs($0.time-Double(reference[1])/30)<0.10}
                    guard studio.frozen?.ball==manualPath && matching.count==1 && matching[0].source == .marked else {throw StudioError("User-marked return cleared the hold or was counted twice.")}
                    studio.hold(); studio.setForecastTiming(.automatic)
                    checkedManual=true
                }
            }
        }
        guard checks.count==16 && pressed && checkedManual && !NSApp.windows.contains(where:{$0.isVisible}) else {throw StudioError("Incomplete held forecast review.")}
        let encoder=JSONEncoder();encoder.outputFormatting=[.prettyPrinted,.sortedKeys]
        try encoder.encode(checks).write(to:URL(fileURLWithPath:args[4]))
        print("Verified 16 held endpoints, native seek, decision-frame causality, and human mark priority.")
    }
}
