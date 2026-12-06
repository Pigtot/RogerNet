// Re-enter a real camera registration and verify how it affects a held bounce on a bare import.
import AppKit
import CryptoKit
import SwiftUI

@main @MainActor enum CheckManualCourtReplay {
    struct Registration: Decodable { let sha256: String }
    static func require(_ value: Bool, _ reason: String) throws {
        if !value { throw StudioError(reason) }
    }
    static func wait(_ reason: String, _ condition: () -> Bool) async throws {
        let end = ContinuousClock.now.advanced(by: .seconds(90))
        while !condition() {
            if ContinuousClock.now >= end { throw StudioError(reason) }
            try await Task.sleep(for: .milliseconds(25))
        }
    }
    static func run() async throws {
        guard CommandLine.arguments.count == 2 else { throw StudioError("Pass the local .app bundle.") }
        let app = NSApplication.shared
        app.setActivationPolicy(.prohibited)
        let resources = URL(fileURLWithPath: CommandLine.arguments[1]).appendingPathComponent("Contents/Resources")
        let s = Studio(resources: resources, rememberWorkspace: false)
        s.openShotDemo(firstBounce: true)
        try require(s.showInspector && s.inspectorSubject == .ball, "The first-bounce example opened the wrong inspector.")
        try await wait("The source demo did not reach its registered issue frame.") {
            s.ready && !s.isSeeking && abs(s.time - 8.3) < 1e-6 && s.finishedScans(at: s.time) &&
                s.issuedCutoff == s.time && s.flight(for: .transformer)?.landing != nil
        }
        guard let clip = s.clip, let layout = clip.court, let camera = CourtProjection(layout, aspect: s.size.width/s.size.height),
              let reference = s.flight(for: .transformer), let foot = reference.landing else { throw StudioError("Missing camera or reference contact.") }
        let sidecar = clip.url.deletingPathExtension().appendingPathExtension("court.json")
        let expected = try JSONDecoder().decode(Registration.self, from: Data(contentsOf: sidecar)).sha256
        let digest = SHA256.hash(data: try Data(contentsOf: clip.url, options: .mappedIfSafe)).map { String(format:"%02x",$0) }.joined()
        try require(digest == expected, "The camera registration belongs to different footage.")
        let issue = s.time, original = s.points
        try require(layout.referenceTime == 7 && s.courtLayout(at: 6.99) == nil,
                    "The bundled reference became available before its calibration frame.")
        let service = [SIMD3(-4.115,-6.4,0), SIMD3(4.115,-6.4,0), SIMD3(-4.115,6.4,0), SIMD3(4.115,6.4,0)].compactMap(camera.image)
        try require(service.count == 4, "Missing image coordinates for the four intersections.")
        s.select(Clip(url: clip.url, track: nil, origin: "Imported"), openingAt: issue)
        try await wait("The bare import did not supply a causal ball forecast.") {
            s.ready && !s.isSeeking && abs(s.time-issue)<1e-6 && s.finishedScans(at: issue) && s.issuedCutoff == s.time && !s.points.isEmpty
        }
        try require(!s.courtAligned && s.flight(for: .transformer)?.landing == nil && s.points == original,
                    "The bare import used an unexpected layout or different raw model inputs.")
        s.showCourtGuide = true
        try require(s.visibleCourtGuide == nil, "A guide appeared on a bare import without calibration.")
        s.startCourtAlignment()
        // Use the same precision available when typing percentages into the application.
        for p in service { s.alignCourt(x: (p.x * 1e8).rounded()/1e8, y: (p.y * 1e8).rounded()/1e8) }
        guard let actual = s.flight(for: .transformer), let ground = actual.landing else { throw StudioError("No manual court bounce.") }
        let miss = hypot((ground.x-foot.x)*s.size.width,(ground.y-foot.y)*s.size.height)
        let delta = abs(actual.remaining-reference.remaining)
        try require(miss < 0.01 && delta < 0.0001 && s.points == original, "Manual geometry changed the model knots or failed to reproduce contact.")
        try require(s.courtLayout(at: issue - 0.01) == nil && s.courtLayout(at: issue) != nil,
                    "Future manual calibration reached an earlier cutoff.")
        func checkbox(in view: NSView) -> NSButton? {
            guard !view.isHiddenOrHasHiddenAncestor else { return nil }
            if let b = view as? NSButton, b.title == "Check court alignment" { return b }
            return view.subviews.lazy.compactMap { checkbox(in: $0) }.first
        }
        var presses = 0
        for scheme: ColorScheme in [.light, .dark] {
            let host = NSHostingView(rootView: ForecastInspector(studio: s).environment(\.colorScheme, scheme))
            host.appearance = NSAppearance(named: scheme == .dark ? .darkAqua : .aqua)
            host.frame = NSRect(x: 0, y: 0, width: 360, height: 1500)
            try await wait("Missing court check in the Ball inspector.") {
                host.layoutSubtreeIfNeeded()
                return checkbox(in: host) != nil
            }
            for enabled in [true, false] {
                guard let b = checkbox(in: host), b.isAccessibilityEnabled(), b.accessibilityPerformPress()
                else { throw StudioError("The accessibility press did not activate the court check.") }
                try await wait("One press did not change the guide.") {
                    host.layoutSubtreeIfNeeded()
                    return (s.visibleCourtGuide != nil) == enabled
                }
                if enabled {
                    guard let guide = s.visibleCourtGuide, guide.lines.count == 5, guide.top.y < guide.base.y
                    else { throw StudioError("Missing projected service boxes or net height.") }
                }
                try require(s.flight(for: .transformer) == actual && s.points == original && s.issuedCutoff == issue,
                            "Toggling the guide changed a forecast.")
                presses += 1
            }
            try require(host.window == nil, "A control test attached a window.")
        }
        s.hold()
        s.viewTargetFrame()
        try await wait("Did not jump to the original bounce frame.") {
            !s.isSeeking && s.time >= issue+actual.remaining && s.time <= issue+actual.remaining+s.frameDuration+1e-5
        }
        try require(s.frozen != nil && s.flight(for: .transformer)?.landing == ground && !s.isCombinedReview,
                    "A held first bounce was replaced at the target frame.")
        try require(!app.isActive && !app.windows.contains(where: { $0.isVisible }), "Process acquired a visible window.")
        let result: [String: Any] = ["movieSHA256":digest,"issueSeconds":issue,"remainingSeconds":actual.remaining,
             "manualVsBundledLandingPixels":miss,"manualVsBundledTimeSeconds":delta,"heldMovieSeconds":s.time,
             "forecastPointsUnchanged":true,"earlierCutoffUsedCalibration":false,"visibleWindows":0,
             "guideIndependentOfForecast":true,"guideHiddenWithoutCalibration":true,
             "bundledReferenceAvailableEarly":false,"guideAccessibilityPressesLightAndDark":presses]
        FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: result, options:[.prettyPrinted,.sortedKeys]))
    }
    static func main() async {
        do { try await run() } catch {
            FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8)); exit(1)
        }
    }
}
