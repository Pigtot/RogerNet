// Compare a held forecast to same-frame detections on all ten local match movies without a visible window.
import AppKit
import CoreGraphics
import Foundation
import SwiftUI

@main @MainActor enum CheckHeldBallFrame {
    struct Request:Decodable { let name:String; let source:Double; let frames:[String:Double] }
    struct Row:Encodable { let name:String; let source, stamp, elapsed:Double; let issueEndpoint:[Double]; let reference:[Double]?, predicted:[Double]?, gap:Double? }
    static func main() async {
        do { try await run() } catch { FileHandle.standardError.write(Data((error.localizedDescription+"\n").utf8)); exit(1) }
    }
    static func run() async throws {
        NSApplication.shared.setActivationPolicy(.prohibited)
        let a=CommandLine.arguments
        let s=Studio(resources:URL(fileURLWithPath:a[1]).appendingPathComponent("Contents/Resources"),rememberWorkspace:false)
        let requests=try JSONDecoder().decode([Request].self,from:Data(contentsOf:URL(fileURLWithPath:a[2])))
        var reports=[Row]()
        func wait(_ phase:String,_ f:()->Bool) async throws {
            let end=ContinuousClock.now.advanced(by:.seconds(45))
            while !f() {
                if ContinuousClock.now>end {throw StudioError("Timed out at "+phase+"; "+String(s.time))}
                try await Task.sleep(for:.milliseconds(25))
            }
        }
        let old = BallObservation(time:0.98,x:0.1,y:0.2), future = BallObservation(time:1.000001,x:0.8,y:0.7)
        guard HeldBallFrame.exactMark([old,future],at:1)==nil else {throw StudioError("Used another movie frame.")}
        for r in requests {
            guard let clip=s.clips.first(where:{$0.url.lastPathComponent==r.name+".mp4"}) else {throw StudioError(r.name)}
            s.setUseReviewedMarks(false); s.setTracking(true); s.setPlayerPoses(false); s.setPlayers(false)
            s.select(clip,openingAt:r.source); s.lead=3; s.showForecastEndpoint=true
            try await wait(r.name+" source") { s.ready && !s.isSeeking && s.finishedScans(at:s.time) && abs(s.time-r.source)<0.0001 && s.point?.horizon==3 }
            s.hold()
            guard let held=s.frozen, s.heldReviewSeconds.contains(2) else {throw StudioError("Missing hold "+r.name)}
            for sec in [1,2] {
                s.viewHeldSecond(Double(sec))
                guard let predictedStamp=r.frames[String(sec)] else {throw StudioError("Missing source timestamp.")}
                try await wait(r.name+" frame "+String(sec)) { !s.isSeeking && s.finishedScans(at:s.time) && s.pausedFrameTime.map{abs($0-predictedStamp)<0.00012}==true }
                let stamp=s.pausedFrameTime!, elapsed=stamp-held.at
                let rows=s.displayedObservationTrail(at:stamp)
                let measured=rows.last.flatMap { stamp-$0.time<=0.0001 && $0.time<=stamp && $0.isVisible ? $0 : nil }
                let gap=s.heldBallFrame
                guard measured?.x==gap.map({ Double($0.measured.x) }), measured?.y==gap.map({ Double($0.measured.y) }), s.frozen?.ball==held.ball, abs((s.heldCursorElapsed ?? -1)-elapsed)<1e-9
                else {throw StudioError("Incorrect displayed frame correspondence in "+r.name)}
                if let gap {
                    let px=(gap.predicted.x-gap.measured.x)*s.size.width, py=(gap.predicted.y-gap.measured.y)*s.size.height
                    guard gap.source == .detector && abs(hypot(px,py)-gap.pixels)<0.0001 else {throw StudioError("Incorrect source or distances.")}
                }
                if let dest=ProcessInfo.processInfo.environment["ROGERNET_PRIVATE_FRAME_OUT"], r.name==requests.first?.name, sec==1 {
                    let render=ImageRenderer(content:PlayerView(studio:s).frame(width:960,height:540))
                    guard let cg=render.cgImage, let png=NSBitmapImageRep(cgImage:cg).representation(using:.png,properties:[:]) else {throw StudioError("No private frame render.")}
                    try png.write(to:URL(fileURLWithPath:dest))
                }
                s.showObservations=false
                guard s.heldBallFrame==nil else {throw StudioError("A hidden observation was still shown.")}
                s.showObservations=true
                reports.append(Row(name:r.name,source:held.at,stamp:stamp,elapsed:elapsed,issueEndpoint:[held.point.x,held.point.y],reference:gap.map{[$0.measured.x,$0.measured.y]},predicted:gap.map{[$0.predicted.x,$0.predicted.y]},gap:gap.map { Double($0.pixels) }))
            }
        }
        guard let review=s.clips.first(where:{$0.url.lastPathComponent=="FZVowjaH2Aw.mp4"}),
              let trace=review.track else {throw StudioError("Missing reviewed source.")}
        s.setUseReviewedMarks(true); s.select(review,openingAt:5); s.lead=3; s.showForecastEndpoint=true
        try await wait("reviewed source") {s.ready && !s.isSeeking && s.canCheckBallTrail && abs(s.time-5)<0.0001}
        s.hold()
        func seek(_ t:Double) async throws {
            s.seek(t)
            try await wait("arbitrary movie time") { !s.isSeeking && abs(s.time-t)<0.0001 && s.pausedFrameTime != nil }
        }
        var seenReview=false
        for row in trace.observations.filter({$0.isVisible && $0.time>5.15 && $0.time<7.8}) {
            try await seek(row.time+0.001)
            if s.heldBallFrame?.source == .reviewed { seenReview=true;break }
        }
        guard seenReview else {throw StudioError("No reviewed comparison on its actual video frame.")}
        let late=6.053, early=5.753
        for (t,x,y) in [(late,0.2,0.3),(early,0.7,0.4)] {
            try await seek(t)
            guard let stamp=s.pausedFrameTime, abs(stamp-t)>0.001, s.heldBallFrame == nil else {throw StudioError("Unexpected mark or a clock-aligned fixture.")}
            s.toggleMarking()
            guard s.canPlacePoint else {throw StudioError("Could not mark the decoded frame.")}
            s.placePoint(x:x,y:y)
            s.toggleMarking()
            guard let g=s.heldBallFrame, g.source == .manual, g.stamp==stamp, g.measured==CGPoint(x:x,y:y) else {
                throw StudioError("The edit was stored at a different time than the displayed picture.")
            }
        }
        try await seek(late)
        guard s.heldBallFrame?.measured==CGPoint(x:0.2,y:0.3) else {throw StudioError("Adding an earlier edit lost the later one.")}
        guard reports.count==20, reports.contains(where:{$0.gap != nil}), !NSApp.windows.contains(where:{$0.isVisible}) else {throw StudioError("Incomplete playback check.")}
        let encoder=JSONEncoder();encoder.outputFormatting=[.prettyPrinted,.sortedKeys]
        try encoder.encode(reports).write(to:URL(fileURLWithPath:a[3]),options:.atomic)
        print("Compared",reports.filter{$0.gap != nil}.count,"same-frame marks at",reports.count,"decoded frames in ten movies.")
    }
}
