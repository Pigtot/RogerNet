// Exercise real movie frame navigation and the frozen path without opening a window.
import AppKit
import AVFoundation
import SwiftUI

@main @MainActor enum CheckHeldSeconds {
    static func main() async throws {
        NSApplication.shared.setActivationPolicy(.prohibited)
        let url = URL(fileURLWithPath: CommandLine.arguments[1]).appendingPathComponent("Contents/Resources")
        let studio = Studio(resources: url, rememberWorkspace: false)
        func wait(_ phase: String, _ ok: () -> Bool) async throws {
            let deadline = ContinuousClock.now.advanced(by: .seconds(55))
            while studio.isSeeking || !ok() {
                if ContinuousClock.now > deadline { throw StudioError("Timed out at " + phase) }
                try await Task.sleep(for: .milliseconds(30))
            }
        }
        studio.openShotDemo()
        try await wait("source") { studio.ready && studio.canCheckTogether && abs(studio.time - 8.3) < 1e-6 }
        let path = studio.ballTrail
        studio.checkBallTrail()
        try await wait("target") { studio.isCombinedReview && abs(studio.time - 11.3) < 1e-5 }
        guard studio.heldReviewSeconds == [1,2,3] else { throw StudioError("Missing issued times.") }
        // Inspect the same accessible controls a keyboard or screen reader user encounters.
        studio.inspectorSubject = .ball
        let inspector = NSHostingView(rootView: ForecastInspector(studio: studio))
        inspector.frame = NSRect(x: 0, y: 0, width: 360, height: 2000)
        func control(_ seconds: Int) -> NSAccessibilityProtocol? {
            inspector.layoutSubtreeIfNeeded()
            let label = "Inspect held forecast at \(seconds) seconds"
            var found: NSAccessibilityProtocol?, visited = Set<ObjectIdentifier>()
            func walk(_ o: AnyObject, _ depth: Int) {
                guard depth < 45, found == nil, visited.insert(ObjectIdentifier(o)).inserted else { return }
                if let a = o as? NSAccessibilityProtocol {
                    if a.accessibilityRole() == .button && (a.accessibilityTitle() == label || a.accessibilityLabel() == label) { found = a; return }
                    for c in a.accessibilityChildren() ?? [] { walk(c as AnyObject, depth+1) }
                }
                if let v = o as? NSView {
                    if let u = NSAccessibility.unignoredDescendant(of: v) { walk(u as AnyObject, depth+1) }
                    for c in v.subviews { walk(c, depth+1) }
                }
            }
            walk(inspector, 0)
            return found
        }
        for s in [2.0, 1.0, 3.0] {
            try await wait("accessible button") { control(Int(s)) != nil }
            guard let button = control(Int(s)), button.isAccessibilityEnabled(), button.accessibilityPerformPress()
            else { throw StudioError("Unable to press the named trail review button.") }
            try await wait("frame") { abs(studio.time - (8.3 + s)) < 0.0001 && studio.pausedFrameTime != nil }
            guard studio.frozen?.ball == path, studio.frozen?.at == 8.3 else { throw StudioError("The issued path changed.") }
            if s < 3 {
                guard !studio.isCheckingPose, let t = studio.heldCursorElapsed, let review = studio.heldBallReview,
                      let expected = path.first(where: { $0.horizon == s }),
                      let cursor = ForecastRibbon.position(at:t, in:review.forecast),
                      hypot(cursor.x - expected.x * studio.size.width, cursor.y - expected.y * studio.size.height) < 0.01
                else { throw StudioError("Wrong cursor or pose on the intermediate frame.") }
                if let out = ProcessInfo.processInfo.environment["ROGERNET_PRIVATE_HELD_FRAME"], s == 1 {
                    try await wait("paused movie") { studio.pausedFrame != nil }
                    let render = ImageRenderer(content: PlayerView(studio:studio).frame(width:960,height:540))
                    guard let cg = render.cgImage, let png = NSBitmapImageRep(cgImage:cg).representation(using:.png,properties:[:]) else {
                        throw StudioError("Could not render the paused player.")
                    }
                    try png.write(to:URL(fileURLWithPath:out))
                }
            } else if !studio.isCombinedReview || studio.heldCursorElapsed != nil { throw StudioError("Incorrect endpoint review.") }
        }
        let run = [RibbonKnot(time:0,point:.zero), RibbonKnot(time:1,point:CGPoint(x:20,y:30))]
        let isolated = RibbonKnot(time:3,point:CGPoint(x:10,y:20))
        guard ForecastRibbon.position(at:0.5,in:[run,[isolated]]) == CGPoint(x:10,y:15),
              ForecastRibbon.position(at:2,in:[run,[isolated]]) == nil,
              ForecastRibbon.position(at:3,in:[run,[isolated]]) == isolated.point,
              ForecastRibbon.position(at:4,in:[run]) == nil else { throw StudioError("Cursor bridged a missing time.") }
        guard !NSApp.windows.contains(where: { $0.isVisible }) else { throw StudioError("Window was shown.") }
        print("PASS. Original forecast at 8.30 s inspected at 9.30, 10.30 and 11.30 s. Endpoints within 0.01 px. No invented position across a gap. Zero visible windows.")
    }
}
