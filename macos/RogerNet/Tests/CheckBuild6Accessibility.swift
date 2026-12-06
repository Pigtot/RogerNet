// Check native inspector and transport controls in process, without attaching them to a window.
import AppKit
import SwiftUI

@main @MainActor enum CheckBuild6Accessibility {
    static func require(_ yes: Bool, _ message: String) throws {
        if !yes { throw StudioError(message) }
    }

    static func wait(_ message: String, until ready: () -> Bool) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(8))
        while !ready() {
            try require(ContinuousClock.now < deadline, message)
            try await Task.sleep(for: .milliseconds(20))
        }
    }

    static func descendants<T: NSView>(_ view: NSView, _ type: T.Type) -> [T] {
        guard !view.isHiddenOrHasHiddenAncestor else { return [] }
        return [view as? T].compactMap { $0 } + view.subviews.flatMap { descendants($0, type) }
    }

    struct PressResult: Encodable {
        let control: String
        let stateAfterPress: [Bool]
        let apiReturned: [Bool]
    }

    struct MenuResult: Encodable {
        let control: String
        let verifiedChoices: [String]
        let unignoredElementLabel: String
        let unignoredElementTitle: String
    }

    struct Run: Encodable {
        let scheme: String
        let checkboxes: [PressResult]
        let menus: [MenuResult]
        let placedBall: [Double]
        let placedCourtCorners: [String]
        let invalidCoordinateCases: Int
        let rejectedDisabledPress: Bool
        let hostWasNeverAttached: Bool
        let processInactiveAtCheckpoints: Bool
    }

    static func run() async throws -> Run {
        let args = CommandLine.arguments
        try require(args.count == 4 && ["light", "dark"].contains(args[3]),
                    "Pass the archived Resources folder, the fixture movie and light or dark.")
        let app = NSApplication.shared
        _ = app.setActivationPolicy(.prohibited)
        let scheme: ColorScheme = args[3] == "dark" ? .dark : .light
        let studio = Studio(resources: URL(fileURLWithPath: args[1]), rememberWorkspace: false)
        // Neither component presents an alert or an import panel. The app's scene is never launched.
        let host = NSHostingView(rootView: VStack {
            Transport(studio: studio)
            ForecastInspector(studio: studio)
        }.environment(\.colorScheme, scheme))
        host.appearance = NSAppearance(named: scheme == .dark ? .darkAqua : .aqua)
        host.frame = NSRect(x: 0, y: 0, width: 950, height: 1800)
        func checkIsolation() throws {
            try require(host.window == nil && !app.isActive && !app.windows.contains(where: { $0.isVisible }),
                        "An accessibility check unexpectedly acquired a window or activated the process.")
        }
        try checkIsolation()
        let movie = URL(fileURLWithPath: args[2])
        studio.open(urls: [movie, movie.deletingPathExtension().appendingPathExtension("roger.json")])
        try await wait("Movie or reviewed marks unavailable.") { studio.ready && studio.hasReviewedMarks }
        studio.setUseReviewedMarks(false)

        func checkbox(_ title: String, value: () -> Bool) async throws -> PressResult {
            func element() -> NSAccessibilityProtocol? {
                host.layoutSubtreeIfNeeded()
                let items = descendants(host, NSButton.self).compactMap { button -> NSAccessibilityProtocol? in
                    guard let item = NSAccessibility.unignoredDescendant(of: button) as? NSAccessibilityProtocol,
                          item.accessibilityRole() == .checkBox, item.isAccessibilityEnabled(),
                          item.accessibilityLabel() == title || item.accessibilityTitle() == title else { return nil }
                    return item
                }
                return items.count == 1 ? items[0] : nil
            }
            try await wait("Expected one enabled checkbox named \(title).") { element() != nil }
            let initial = value()
            var returns: [Bool] = [], states: [Bool] = []
            for expected in [!initial, initial] {
                try checkIsolation()
                guard let item = element(),
                      (item.accessibilityValue() as? NSNumber)?.boolValue == !expected else {
                    throw StudioError("Unexpected initial value for \(title).")
                }
                // Record the method return separately. Never send a second press as a retry.
                let accepted = item.accessibilityPerformPress()
                returns.append(accepted)
                try require(accepted, "Native accessibility press returned false for " + title)
                try await wait("Press did not update both the app and the readable value for \(title).") {
                    value() == expected && (element()?.accessibilityValue() as? NSNumber)?.boolValue == expected
                }
                states.append(value())
            }
            return PressResult(control: title, stateAfterPress: states, apiReturned: returns)
        }

        func menu(_ title: String, choices: [String], modelIndex: () -> Int?) async throws -> MenuResult {
            func popup() -> NSPopUpButton? {
                host.layoutSubtreeIfNeeded()
                let items = descendants(host, NSPopUpButton.self).filter { $0.accessibilityLabel() == title && $0.isEnabled }
                return items.count == 1 ? items[0] : nil
            }
            func spokenValue(_ p: NSPopUpButton) -> String? {
                guard let element = NSAccessibility.unignoredDescendant(of: p) as? NSAccessibilityProtocol,
                      element.accessibilityRole() == .popUpButton,
                      element.accessibilityLabel() == title || element.accessibilityTitle() == title
                else { return nil }
                return element.accessibilityValue() as? String
            }
            try await wait("Expected one enabled menu named \(title).") { popup() != nil }
            guard let first = popup(), let initial = modelIndex(), choices.indices.contains(initial),
                  let firstElement = NSAccessibility.unignoredDescendant(of: first) as? NSAccessibilityProtocol,
                  first.indexOfSelectedItem == initial, spokenValue(first) == choices[initial],
                  first.itemArray.map({ $0.accessibilityLabel() }) == choices.map(Optional.some)
            else { throw StudioError("Menu names or initial selection mismatch for \(title).") }
            // Dispatch the native action directly. Opening a menu would require a window.
            let indices = (1...choices.count).map { (initial + $0) % choices.count }
            for i in indices {
                try checkIsolation()
                guard let p = popup(), let action = p.action, p.target != nil else {
                    throw StudioError("Missing target/action for \(title).")
                }
                p.selectItem(at: i)
                try require(p.sendAction(action, to: p.target), "Undelivered menu action for \(title).")
                try await wait("Wrong selection or app state for \(title), option \(choices[i]).") {
                    guard let p = popup() else { return false }
                    return p.indexOfSelectedItem == i && p.selectedItem?.accessibilityLabel() == choices[i]
                        && spokenValue(p) == choices[i] && modelIndex() == i
                }
            }
            // Assert the name on the returned element as well as the underlying view.
            return MenuResult(control: title, verifiedChoices: indices.map { choices[$0] },
                              unignoredElementLabel: firstElement.accessibilityLabel() ?? "",
                              unignoredElementTitle: firstElement.accessibilityTitle() ?? "")
        }

        studio.setComparison(false)
        let speeds: [Float] = [0.25, 0.5, 1, 2]
        let models: [BallMethod] = [.transformer, .gru, .pinn]
        let leads: [Double] = [0.2, 0.5, 1, 2, 3, 4, 5]
        var menus: [MenuResult] = []
        menus.append(try await menu("Playback speed", choices: ["Quarter speed", "Half speed", "Normal speed", "Double speed"]) {
            speeds.firstIndex(of: studio.rate)
        })
        menus.append(try await menu("Ball model", choices: ["Transformer", "GRU", "PINN"]) {
            models.firstIndex(of: studio.method)
        })
        menus.append(try await menu("Ball look-ahead", choices: ["0.2 s", "0.5 s", "1 s", "2 s", "3 s", "4 s", "5 s"]) {
            leads.firstIndex(of: studio.lead)
        })
        var checks: [PressResult] = []
        studio.lead = 0.5
        checks.append(try await checkbox("Compare models") { studio.comparingModels })
        #if ROGERNET_MATCH_EDITING
        studio.setBallView(.shot)
        checks.append(try await checkbox("Possible rebound") { studio.showRebound })
        studio.setBallView(.rally)
        studio.lead = 3
        #else
        checks.append(try await checkbox("Target marker") { studio.showForecastEndpoint })
        studio.lead = 3
        checks.append(try await checkbox("Forecast position trail") { studio.showForecastEndpoint })
        #endif
        checks.append(try await checkbox("Observed ball") { studio.showObservations })
        checks.append(try await checkbox("Detect ball") { studio.trackingEnabled })
        checks.append(try await checkbox("Use reviewed marks") { studio.useReviewedMarks })
        studio.inspectorSubject = .players
        checks.append(try await checkbox("Foot trails · 3 s") { studio.showPlayers })
        guard let foot = descendants(host, NSButton.self).first(where: { $0.title == "Foot trails · 3 s" }),
              let item = NSAccessibility.unignoredDescendant(of: foot) as? NSAccessibilityProtocol else {
            throw StudioError("Missing checkbox for disabled action test.")
        }
        let original = studio.showPlayers
        foot.isEnabled = false
        let disabledPress = item.accessibilityPerformPress()
        try require(!disabledPress && studio.showPlayers == original, "Disabled checkbox consumed a press.")
        foot.isEnabled = true
        // Drive the real fields and the form's local key handler. Never post an event to the app or OS.
        studio.setUseReviewedMarks(true)
        try await wait("No paused fixture frame to mark.") { studio.ready && !studio.isSeeking && !studio.isPlaying }
        studio.toggleMarking()
        func form() -> PointEntryForm? {
            host.layoutSubtreeIfNeeded()
            let forms = descendants(host, PointEntryForm.self)
            return forms.count == 1 ? forms[0] : nil
        }
        func fields(_ form: PointEntryForm) throws -> (NSTextField, NSTextField) {
            func field(_ label: String) throws -> NSTextField {
                let items = descendants(form, NSTextField.self).filter { f in
                    guard f.isEditable && f.isEnabled && f.acceptsFirstResponder,
                          let e = NSAccessibility.unignoredDescendant(of: f) as? NSAccessibilityProtocol
                    else { return false }
                    return e.accessibilityRole() == .textField && e.accessibilityLabel() == label
                }
                try require(items.count == 1, "Missing editable field " + label)
                return items[0]
            }
            return try (field("Horizontal position, percent from left"), field("Vertical position, percent from top"))
        }
        func edit(_ field: NSTextField, _ text: String, in form: PointEntryForm) throws {
            guard let e = NSAccessibility.unignoredDescendant(of: field) as? NSAccessibilityProtocol else {
                throw StudioError("Position field has no accessibility element.")
            }
            e.setAccessibilityValue(text)
            try require(field.stringValue == text, "Position field did not accept the accessible value.")
            form.controlTextDidChange(Notification(name: NSControl.textDidChangeNotification, object: field))
        }
        func shortcut(_ form: PointEntryForm, modifiers: NSEvent.ModifierFlags = [.command]) throws -> Bool {
            try checkIsolation()
            guard let event = NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: modifiers,
                                               timestamp: 0, windowNumber: 0, context: nil, characters: "\r",
                                               charactersIgnoringModifiers: "\r", isARepeat: false, keyCode: 36)
            else { throw StudioError("Could not construct a local Return event.") }
            return form.performKeyEquivalent(with: event)
        }
        func submitControl(_ title: String, _ form: PointEntryForm) throws -> NSButton {
            let buttons = descendants(form, NSButton.self).filter {
                guard let e = NSAccessibility.unignoredDescendant(of: $0) as? NSAccessibilityProtocol else { return false }
                return e.accessibilityRole() == .button && (e.accessibilityLabel() == title || e.accessibilityTitle() == title)
            }
            try require(buttons.count == 1, "Missing confirmation button for " + title)
            return buttons[0]
        }
        try await wait("Ball coordinate form did not appear.") { form() != nil }
        guard let ballForm = form() else { throw StudioError("Ball coordinate form unavailable.") }
        let (x, y) = try fields(ballForm)
        let ballButton = try submitControl("Place ball mark", ballForm)
        // Modern AppKit inserts internal key views inside native text fields.
        func nextFormControl(after start: NSView) -> NSView? {
            var seen = Set([ObjectIdentifier(start)])
            var current = start.nextKeyView
            while let node = current, seen.insert(ObjectIdentifier(node)).inserted {
                if node === x || node === y || node === ballButton { return node }
                current = node.nextKeyView
            }
            return nil
        }
        try require(nextFormControl(after: x) === y && nextFormControl(after: y) === ballButton,
                    "Tab order should reach Y after X and the placement button after Y.")
        try edit(y, "37.5", in: ballForm)
        for invalid in ["", "-1", "100.01", "NaN", "abc"] {
            try edit(x, invalid, in: ballForm)
            let handled = try shortcut(ballForm)
            try require(!ballButton.isEnabled && !handled && studio.pointDraft == nil && studio.pointStatus == nil,
                        "Invalid coordinate accepted.")
        }
        try edit(x, "62.5", in: ballForm)
        try require(ballButton.isEnabled && studio.pointDraft == CGPoint(x: 0.625, y: 0.375), "Draft position mismatch.")
        let placed = try shortcut(ballForm)
        try require(placed, "Keyboard confirmation was not handled.")
        try await wait("Ball mark did not reach the observation history.") {
            studio.history.contains { $0.x == 0.625 && $0.y == 0.375 } && studio.pointStatus?.hasPrefix("Ball marked") == true
        }
        studio.startCourtAlignment()
        let corners: [(String, String, String)] = [
            ("far left", "32", "31"), ("far right", "68", "31"),
            ("near left", "16", "81"), ("near right", "84", "81")
        ]
        try await wait("Court form did not replace ball form.") { form().map { $0 !== ballForm } ?? false }
        #if ROGERNET_MATCH_EDITING
        // A different paused image cannot complete an earlier image's four-point calibration.
        let start = studio.time
        studio.alignCourt(x: 0.32, y: 0.31)
        try require(studio.courtClicks.count == 1, "Expected a partial calibration.")
        studio.alignCourt(x: 0.32, y: 0.31)
        try require(studio.courtClicks.count == 1 && studio.courtAlignmentIssue?.contains("already marked") == true,
                    "A repeated coordinate advanced the court prompt.")
        studio.seek(start + 0.2)
        try await wait("Seeking did not discard the incomplete geometry.") {
            !studio.isSeeking && studio.courtClicks.isEmpty && studio.courtAlignmentIssue?.contains("frame changed") == true
        }
        #endif
        for (index, corner) in corners.enumerated() {
            guard let f = form() else { throw StudioError("Court form unavailable.") }
            let (horizontal, vertical) = try fields(f)
            let button = try submitControl("Place " + corner.0 + " corner", f)
            try require(studio.courtCornerName == corner.0 && studio.courtClicks.count == index, "Wrong corner prompt.")
            #if ROGERNET_MATCH_EDITING
            if index == 3 {
                let previous = studio.courtClicks
                // A distinct point left of the near-left sideline reverses the near baseline.
                try edit(horizontal, "8", in: f); try edit(vertical, "81", in: f)
                let rejected = try shortcut(f)
                try require(rejected && studio.courtAlignmentIssue != nil && studio.courtClicks == previous,
                            "An invalid fourth corner discarded good data or registered a bad court.")
                let undo = try submitControl("Undo last court corner", f)
                try require(undo.isEnabled && f.fittingSize.width <= 280, "Narrow form or undo is unavailable.")
                undo.performClick(nil)
                try await wait("Undo did not restore the third corner for correction.") {
                    studio.courtClicks.count == 2 && studio.courtCornerName == "near left" && studio.pointDraft == CGPoint(x: 0.16, y: 0.81)
                }
                f.refresh()
                let restored = try shortcut(f)
                try require(restored && studio.courtClicks == previous, "Could not restore the third corner.")
            }
            #endif
            try edit(horizontal, corner.1, in: f)
            try edit(vertical, corner.2, in: f)
            try require(button.isEnabled, "Corner confirmation is disabled.")
            let accepted = try shortcut(f)
            try require(accepted, "Court shortcut not handled.")
            if index < 3 {
                let expected = CourtCorners.Corner(x: Double(corner.1)! / 100, y: Double(corner.2)! / 100)
                try require(studio.courtClicks.count == index + 1 && studio.courtClicks.last == expected, "Incorrect court coordinate.")
            }
        }
        try require(!studio.aligningCourt && studio.courtAligned && studio.pointStatus == "Four corners placed. Court aligned.",
                    "Four keyboard points did not produce a valid projection.")
        try await wait("Finished editor did not disappear.") { form() == nil }
        #if ROGERNET_MATCH_EDITING
        let t1 = studio.time
        guard let firstCourt = studio.courtLayout(at: t1) else { throw StudioError("Missing first calibration.") }
        try require(studio.courtLayout(at: start) == nil, "An earlier raw frame inherited a future calibration.")
        studio.seek(t1 + 1.0)
        try await wait("Later court frame unavailable.") { !studio.isSeeking && studio.time > t1 + 0.9 }
        let t2 = studio.time
        studio.startCourtAlignment()
        for p in firstCourt.corners { studio.alignCourt(x: p.x + 0.025, y: p.y) }
        guard let secondCourt = studio.courtLayout(at: t2) else { throw StudioError("Missing realignment.") }
        try require(firstCourt != secondCourt && studio.courtLayout(at: t1) == firstCourt,
                    "Later camera geometry overwrote the prior registration.")
        studio.seek(t1)
        try await wait("Rewind did not restore the original camera.") {
            !studio.isSeeking && studio.time == t1 && studio.courtLayout(at: studio.time) == firstCourt
        }
        #endif
        try checkIsolation()
        return Run(scheme: args[3], checkboxes: checks, menus: menus, placedBall: [0.625, 0.375],
                   placedCourtCorners: corners.map { $0.0 }, invalidCoordinateCases: 5,
                   rejectedDisabledPress: !disabledPress, hostWasNeverAttached: host.window == nil,
                   processInactiveAtCheckpoints: !app.isActive)
    }

    static func main() async {
        do {
            let output = try await run()
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            FileHandle.standardOutput.write(try encoder.encode(output))
            FileHandle.standardOutput.write(Data([10]))
        } catch {
            FileHandle.standardError.write(Data("Accessibility check failed. \(error.localizedDescription)\n".utf8))
            exit(1)
        }
    }
}
