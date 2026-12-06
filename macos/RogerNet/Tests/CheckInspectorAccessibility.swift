// Exercise meaningful inspector names and native accessibility presses without taking keyboard focus.
import AppKit
import SwiftUI

@main @MainActor enum CheckInspectorAccessibility {
    static func checkboxes(in view: NSView) -> [NSButton] {
        var found = view.subviews.flatMap { checkboxes(in: $0) }
        if let button = view as? NSButton { found.append(button) }
        return found
    }

    static func wait(_ reason: String, until ready: () -> Bool) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(8))
        while !ready() {
            guard ContinuousClock.now < deadline else { throw StudioError(reason) }
            try await Task.sleep(for: .milliseconds(20))
        }
    }

    static func main() async throws {
        guard CommandLine.arguments.count == 3 else {
            throw StudioError("Pass the compiled app Resources folder and a movie with reviewed marks.")
        }
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        app.finishLaunching()
        let studio = Studio(resources: URL(fileURLWithPath: CommandLine.arguments[1]), rememberWorkspace: false)
        let movie = URL(fileURLWithPath: CommandLine.arguments[2])
        let host = NSHostingView(rootView: StudioView(studio: studio))
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1190, height: 730),
                              styleMask: [.titled, .resizable], backing: .buffered, defer: false)
        window.contentView = host
        window.orderBack(nil)
        defer { window.orderOut(nil) }
        studio.open(urls: [movie, movie.deletingPathExtension().appendingPathExtension("roger.json")])
        try await wait("Expected a movie with paired reviewed marks.") { studio.ready && studio.hasReviewedMarks }
        studio.setUseReviewedMarks(false)

        func exercise(_ title: String, value: () -> Bool) async throws {
            func control() -> NSAccessibilityProtocol? {
                let matching = checkboxes(in: host).compactMap { button -> NSAccessibilityProtocol? in
                    guard !button.isHiddenOrHasHiddenAncestor,
                          let element = NSAccessibility.unignoredDescendant(of: button) as? NSAccessibilityProtocol,
                          element.accessibilityRole() == .checkBox,
                          element.accessibilityLabel() == title || element.accessibilityTitle() == title else { return nil }
                    return element
                }
                return matching.count == 1 ? matching[0] : nil
            }
            try await wait("Expected one named checkbox for \(title).") { control() != nil }
            let initial = value()
            var acknowledged = 0
            for expected in [!initial, initial] {
                guard let element = control(),
                      (element.accessibilityValue() as? NSNumber)?.boolValue == !expected else {
                    throw StudioError("Unexpected initial accessibility state for \(title).")
                }
                // AppKit cells can change value even when this direct method returns false.
                // Send one press, record the return separately and verify both effects.
                if element.accessibilityPerformPress() { acknowledged += 1 }
                try await wait("Accessibility press failed to update \(title).") {
                    value() == expected && (control()?.accessibilityValue() as? NSNumber)?.boolValue == expected
                }
            }
            print("\(title) verified both state changes. Direct method returned true \(acknowledged)/2 times.")
        }
        func verifyBallView(at lead: Double) async throws {
            studio.lead = lead
            let names = ["This shot", "Next \(StudioClock.lead(lead)) s"]
            func picker(in view: NSView) -> NSSegmentedControl? {
                guard !view.isHiddenOrHasHiddenAncestor else { return nil }
                if let p = view as? NSSegmentedControl, p.segmentCount == 2,
                   (0..<2).map({ p.label(forSegment:$0) ?? "" }) == names { return p }
                return view.subviews.lazy.compactMap { picker(in:$0) }.first
            }
            try await wait("Ball view must expose its current two options.") { picker(in:host) != nil }
            for (index,expected) in [(0,BallView.shot),(1,BallView.rally)] {
                guard let p = picker(in:host), let group = NSAccessibility.unignoredDescendant(of:p) as? NSAccessibilityProtocol,
                      group.accessibilityRole()?.rawValue == "AXRadioGroup", group.accessibilityLabel() == "Ball view",
                      let element = (group.accessibilityChildren() ?? []).compactMap({ $0 as? NSAccessibilityProtocol }).first(where: {
                          $0.accessibilityLabel() == names[index] || $0.accessibilityTitle() == names[index]
                      }), element.isAccessibilityEnabled() else { throw StudioError("Missing enabled Ball view option \(names[index]).") }
                let acknowledged = element.accessibilityPerformPress()
                try await wait("Press on \(names[index]) did not select its native and model values.") {
                    picker(in:host)?.selectedSegment == index && studio.ballView == expected
                }
                print("Ball view option \(names[index]) selected. Direct accessibility method returned \(acknowledged).")
            }
        }
        try await exercise("Compare models") { studio.comparingModels }
        try await verifyBallView(at: 0.5)
        try await verifyBallView(at: 3)
        try await exercise("Observed ball") { studio.showObservations }
        try await exercise("Detect ball") { studio.trackingEnabled }
        try await exercise("Use reviewed marks") { studio.useReviewedMarks }
        studio.inspectorSubject = .players
        try await exercise("Foot trails · 3 s") { studio.showPlayers }
        print("Verified five named checkboxes and the two Ball view options at two forecast leads.")
    }
}
