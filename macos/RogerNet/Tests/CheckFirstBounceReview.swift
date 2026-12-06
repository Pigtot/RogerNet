// Exercise a held prediction and a deliberately offset review mark on decoded ATP footage.
import AppKit
import Foundation
import SwiftUI

@main @MainActor enum CheckFirstBounceReview {
    static func wait(_ context: String, _ until: () -> Bool) async throws {
        let end = ContinuousClock.now.advanced(by: .seconds(45))
        while !until() {
            guard ContinuousClock.now < end else { throw StudioError("Timed out at " + context) }
            try await Task.sleep(for: .milliseconds(30))
        }
    }
    static func action(_ root: NSView, _ label: String) -> NSAccessibilityProtocol? {
        root.layoutSubtreeIfNeeded()
        var found: NSAccessibilityProtocol?, visited=Set<ObjectIdentifier>()
        func walk(_ obj: AnyObject, _ depth: Int) {
            guard found == nil, depth<40, visited.insert(ObjectIdentifier(obj)).inserted else {return}
            if let view=obj as? NSView,view.isHiddenOrHasHiddenAncestor {return}
            if let a=obj as? NSAccessibilityProtocol {
                if a.accessibilityRole() == .button && (a.accessibilityLabel()==label || a.accessibilityTitle()==label) {found=a;return}
                for item in a.accessibilityChildren() ?? [] {walk(item as AnyObject,depth+1)}
            }
            if let v=obj as? NSView {
                if let e=NSAccessibility.unignoredDescendant(of:v) {walk(e as AnyObject,depth+1)}
                for c in v.subviews {walk(c,depth+1)}
            }
        }
        walk(root,0)
        return found
    }
    static func run() async throws {
        NSApplication.shared.setActivationPolicy(.prohibited)
        let bundle = URL(fileURLWithPath: CommandLine.arguments[1]).appendingPathComponent("Contents/Resources")
        let s = Studio(resources: bundle, rememberWorkspace: false)
        s.openShotDemo(firstBounce: true)
        try await wait("demo bounce") { s.canCheckFirstBounce && !s.isPlaying && s.pausedFrameTime != nil }
        guard let p = s.point else { throw StudioError("Missing initial bounce estimate") }
        let host = NSHostingView(rootView: ForecastInspector(studio: s).environment(\.colorScheme, .light))
        host.frame = NSRect(x:0,y:0,width:360,height:1500)
        try await wait("named Check first bounce button") { action(host, "Check first bounce…") != nil }
        guard let button = action(host, "Check first bounce…"), button.isAccessibilityEnabled() else {
            throw StudioError("The bounce review button is unavailable")
        }
        _ = button.accessibilityPerformPress()
        try await wait("estimated frame") { s.markingBounce && s.canPlacePoint && s.time > (s.frozen?.at ?? 999) }
        guard let held = s.frozen, let predicted = s.targetTime, s.targetMark == nil,
              s.comparison == nil, s.bounceOverlay == nil, s.bounceMeasurement == nil else {
            throw StudioError("An ordinary ball mark must never become a reviewed ground contact.")
        }
        guard let first = s.pausedFrameTime else { throw StudioError("No decoded frame") }
        s.stepFrame(1)
        try await wait("adjacent frame") { s.canPlacePoint && (s.pausedFrameTime ?? 0) > first }
        let stamp = s.pausedFrameTime!
        s.placePoint(x: -.infinity, y: p.y)
        guard s.bounceMeasurement == nil, s.markingBounce else { throw StudioError("Invalid mark accepted") }
        let move = (p.x < 0.95 ? 24.0 : -24.0) / s.size.width
        s.placePoint(x: p.x + move, y: p.y)
        guard let m = s.bounceOverlay, abs(m.pixels-24) < 0.0001, abs(m.timing-(predicted-stamp)) < 1e-8,
              m.timing < 0, m.summary.contains("early"), !s.markingBounce, s.targetMark == nil, s.frozen?.at == held.at,
              s.frozen?.point == held.point else { throw StudioError("Wrong review score or changed prediction") }
        print("Decoded contact at \(m.stamp), held at \(held.at), result: \(m.summary)")
        s.stepFrame(1)
        try await wait("leaving the contact frame") { (s.pausedFrameTime ?? 0) > stamp && !s.isSeeking }
        guard s.bounceOverlay == nil, s.bounceMeasurement != nil else { throw StudioError("Mark followed the wrong picture") }
        let dark = NSHostingView(rootView: ForecastInspector(studio: s).environment(\.colorScheme, .dark))
        dark.appearance = NSAppearance(named: .darkAqua)
        dark.frame = NSRect(x:0,y:0,width:360,height:1500)
        try await wait("dark appearance re-mark button") { action(dark, "Mark first bounce again…") != nil }
        _ = action(dark, "Mark first bounce again…")?.accessibilityPerformPress()
        try await wait("remark") { s.markingBounce && s.canPlacePoint }
        s.cancelBounceMark()
        guard s.bounceMeasurement?.stamp == stamp else { throw StudioError("Cancel lost recorded contact") }
        s.hold()
        guard s.frozen == nil, s.bounceMeasurement == nil, !s.markingBounce else { throw StudioError("Review leaked into live mode") }
        print("Wrong-frame suppression, cancellation and resume passed.")
    }
    static func main() async {
        do { try await run() } catch { fputs("\(error.localizedDescription)\n", stderr); exit(1) }
    }
}
