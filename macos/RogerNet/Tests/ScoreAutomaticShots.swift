// Collect actual native endpoints after all automatically detected contacts. Scoring labels stay outside Studio.
import AppKit
import Foundation

@main @MainActor enum ScoreAutomaticShots {
    struct Clip: Decodable { let group,name:String; let movie:String?; let frames:Int; let starts:[Int]; let expected:[[Int]] }
    struct Row: Encodable { let name,group:String; let available,proposed:Int; let issue:Int?; let half,three:[Double]? }
    static func main() async throws {
        NSApplication.shared.setActivationPolicy(.prohibited)
        let a=CommandLine.arguments
        let res=URL(fileURLWithPath:a[1]).appendingPathComponent("Contents/Resources")
        let studio=Studio(resources:res,rememberWorkspace:false)
        let clips=try JSONDecoder().decode([Clip].self,from:Data(contentsOf:URL(fileURLWithPath:a[2])))
        func wait(_ phase:String,_ f:()->Bool) async throws {
            let deadline=ContinuousClock.now.advanced(by:.seconds(25))
            while !f() {if ContinuousClock.now>deadline {throw StudioError("Timeout "+phase+" at "+String(studio.time))};try await Task.sleep(for:.milliseconds(12))}
        }
        var result=[Row]()
        for c in clips where c.movie != nil {
            studio.open(urls:[URL(fileURLWithPath:c.movie!)])
            try await wait("movie"){studio.ready && studio.clip?.url.path==c.movie && !studio.isSeeking}
            studio.setPlayers(false);studio.setPlayerPoses(false);studio.setForecastTiming(.automatic)
            studio.showForecastEndpoint=true;studio.lead=3
            for (i,pair) in c.expected.enumerated() {
                let hit=pair[1], available=pair[0]
                var issue:Int?,half:[Double]?,three:[Double]?
                let next=i+1<c.expected.count ? c.expected[i+1][0] : c.frames
                let until=min(c.frames,next,hit+28,c.starts.first(where:{$0>hit}) ?? c.frames)
                for f in stride(from:hit+9,to:until,by:2) {
                    let t=Double(f)/30
                    studio.seek(t)
                    try await wait("issue "+c.name){!studio.isSeeking && abs(studio.time-t)<1e-5 && studio.pausedFrameTime != nil && studio.finishedScans(at:t) && studio.timingAnalysisFinished}
                    guard let contact=studio.timedContact(at:t),abs(contact-Double(hit)/30)<1e-6 else {continue}
                    if let h=studio.points.first(where:{$0.horizon==0.5}),let p=studio.points.first(where:{$0.horizon==3}),studio.issuedCutoff.map({abs($0-t)<1e-5})==true {
                        guard studio.racketHits.isEmpty && studio.history.allSatisfy({$0.time<=t}) else {throw StudioError("Manual mark or future input.")}
                        issue=f;half=[h.x,h.y];three=[p.x,p.y];break
                    }
                }
                result.append(Row(name:c.name,group:c.group,available:available,proposed:hit,issue:issue,half:half,three:three))
            }
        }
        let enc=JSONEncoder();enc.outputFormatting=[.prettyPrinted,.sortedKeys];try enc.encode(result).write(to:URL(fileURLWithPath:a[3]))
        print("Three-second native endpoints:",result.compactMap(\.issue).count,"from",result.count,"automatic decisions.")
    }
}
