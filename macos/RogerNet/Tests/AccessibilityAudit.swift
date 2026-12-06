// Run Apple's macOS accessibility audit on the public viewer's empty, movie and player screens.
import AppKit
import Foundation
import XCTest

@MainActor final class AccessibilityAudit: XCTestCase {
    func testPublicScreens() throws {
        let config = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "AuditConfig", withExtension: "plist"))
        let values = try PropertyListDecoder().decode([String: String].self, from: Data(contentsOf: config))
        let target = try XCTUnwrap(values["app"])
        let movie = try XCTUnwrap(values["movie"])
        let app = XCUIApplication(url: URL(fileURLWithPath: target))
        if let appearance = values["appearance"] {
            app.launchArguments += ["-AppleInterfaceStyle", appearance]
        }
        app.launch()
        defer { app.terminate() }
        func foreground() {
            if app.state != .runningForeground { app.activate() }
            XCTAssertTrue(app.wait(for: .runningForeground, timeout: 5))
        }
        var issues = [[String: String]](), screens = [String]()
        func capture(_ label: String) throws {
            foreground()
            let window = app.windows.firstMatch
            XCTAssertTrue(window.waitForExistence(timeout: 10))
            try app.performAccessibilityAudit(for: .all) { issue in
                let element = issue.element.flatMap { $0.exists ? $0.debugDescription : nil }
                issues.append(["screen": label, "type": String(issue.auditType.rawValue),
                               "description": issue.compactDescription, "detail": issue.detailedDescription,
                               "element": element ?? ""])
                // Findings are saved across all screens and cause a test failure after the last audit.
                return true
            }
            foreground()
            let hierarchy = XCTAttachment(string: window.debugDescription)
            hierarchy.name = label + " accessibility hierarchy"
            hierarchy.lifetime = .keepAlways
            add(hierarchy)
            screens.append(label)
            let object: [String: Any] = ["screens": screens, "issues": issues]
            let data = try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
            let findings = XCTAttachment(data: data, uniformTypeIdentifier: "public.json")
            findings.name = "AuditResults.json"
            findings.lifetime = .keepAlways
            add(findings)
            print("ROGERNET_AUDIT_JSON " + data.base64EncodedString())
            let shot = window.screenshot()
            let png = FileManager.default.temporaryDirectory.appendingPathComponent("RogerNet-audit-" + UUID().uuidString + ".png")
            try shot.pngRepresentation.write(to: png)
            print("ROGERNET_SCREEN_PNG " + png.path)
            let attachment = XCTAttachment(screenshot: shot)
            attachment.name = label
            attachment.lifetime = .keepAlways
            add(attachment)
        }
        XCTAssertTrue(app.windows.firstMatch.waitForExistence(timeout: 15))
        if values["hierarchy"] != "1" { try capture("Empty library") }
        app.menuBars.menuBarItems["Help"].click()
        XCTAssertTrue(app.menuItems["Privacy Policy"].exists)
        XCTAssertTrue(app.menuItems["Contact Support"].exists)
        app.typeKey(.escape, modifierFlags: [])
        // Use the same macOS document-open event as Finder's Open With command.
        // A picker can dismiss itself while XCTest is resolving its default button.
        let file = URL(fileURLWithPath: movie)
        let movieName = file.deletingPathExtension().lastPathComponent
        let opened = expectation(description: "Launch Services delivered the requested movie")
        NSWorkspace.shared.open([file], withApplicationAt: URL(fileURLWithPath: target),
                                configuration: .init()) { application, error in
            XCTAssertNil(error)
            XCTAssertNotNil(application)
            opened.fulfill()
        }
        wait(for: [opened], timeout: 15)
        app.activate()
        let loaded = app.sliders["Video timeline"]
        guard loaded.waitForExistence(timeout: 20), app.windows.firstMatch.debugDescription.contains(movieName) else {
            XCTFail("Expected the imported movie \(movieName) in the viewer: " + app.debugDescription)
            return
        }
        print("ROGERNET_IMPORTED_MOVIE " + movieName)
        let players = app.descendants(matching: .any).matching(NSPredicate(format: "label == %@", "Players")).firstMatch
        XCTAssertTrue(players.waitForExistence(timeout: 20), "Players inspector control absent: " + app.debugDescription)
        if values["hierarchy"] == "1" {
            var states = [[String: Any]]()
            func inspect(_ label: String) throws {
                foreground()
                var errors = [String]()
                try app.performAccessibilityAudit(for: .parentChild) { issue in
                    // A mismatched element can disappear before XCTest resolves its handle.
                    // Store Apple's description and snapshot the live window independently.
                    let element = issue.element.flatMap { $0.exists ? $0.debugDescription : nil }
                    errors.append(element ?? issue.detailedDescription)
                    return true
                }
                foreground()
                let tree = app.windows.firstMatch.debugDescription
                XCTAssertTrue(tree.contains(movieName), "The requested movie was absent during " + label)
                states.append(["state": label, "apple": errors, "tree": tree])
                let data = try JSONSerialization.data(withJSONObject: states, options: [.sortedKeys])
                let file = FileManager.default.temporaryDirectory.appendingPathComponent("RogerNet-tree-" + UUID().uuidString + ".json")
                try data.write(to: file, options: .atomic)
                print("ROGERNET_HIERARCHY_FILE " + file.path)
            }
            try inspect("Immediately after import")
            try inspect("Repeated on same screen")
            foreground()
            players.click()
            XCTAssertTrue(checkbox("Stick figures").waitForExistence(timeout: 5))
            try inspect("Players on selection")
            foreground()
            app.radioButtons["Ball"].click()
            XCTAssertTrue(checkbox("Compare models").waitForExistence(timeout: 5))
            try inspect("Ball after switching back")
            foreground()
            app.typeKey("k", modifierFlags: [.command, .shift])
            XCTAssertEqual(String(describing: checkbox("Compare models").value ?? ""), "1")
            try inspect("Ball compare enabled")
            foreground()
            app.typeKey("i", modifierFlags: [.control, .command])
            XCTAssertFalse(checkbox("Compare models").exists)
            try inspect("Inspector hidden")
            foreground()
            app.typeKey("i", modifierFlags: [.control, .command])
            XCTAssertTrue(checkbox("Compare models").waitForExistence(timeout: 5))
            try inspect("Inspector restored")
            return
        }
        func checkbox(_ title: String) -> XCUIElement {
            app.checkBoxes.matching(NSPredicate(format: "label == %@ OR title == %@", title, title)).firstMatch
        }
        try capture("Imported movie and thumbnail")
        for title in ["Compare models", "Observed ball", "Detect ball"] {
            XCTAssertTrue(checkbox(title).exists, "Missing named inspector checkbox for \(title)")
        }
        let ballGroup = app.radioGroups.matching(NSPredicate(format: "label == %@ OR title == %@", "Ball view", "Ball view")).firstMatch
        XCTAssertTrue(ballGroup.waitForExistence(timeout: 5), "Missing named Ball view radio group")
        func ballOption(_ name: String) -> XCUIElement {
            ballGroup.radioButtons.matching(NSPredicate(format: "label == %@ OR title == %@", name, name)).firstMatch
        }
        let shotOption = ballOption("This shot"), rallyOption = ballOption("Next 3 s")
        XCTAssertTrue(shotOption.waitForExistence(timeout:5), "Missing first-bounce Ball view option")
        XCTAssertTrue(rallyOption.waitForExistence(timeout:5), "Missing three-second Ball view option")
        for option in [shotOption,rallyOption] {
            guard option.exists else { continue }
            option.click()
            XCTAssertTrue(option.isSelected || (option.value as? NSNumber)?.boolValue == true ||
                          String(describing: option.value ?? "") == "1", "Ball view selection is unreadable after a press.")
        }
        foreground()
        players.click()
        foreground()
        let tree = app.debugDescription
        print("ROGERNET_PLAYERS_TREE " + Data(tree.utf8).base64EncodedString())
        XCTAssertTrue(checkbox("Foot trails · 3 s").exists)
        let figures = checkbox("Stick figures")
        guard figures.waitForExistence(timeout: 5) else { XCTFail("Missing named Stick figures control"); return }
        if String(describing: figures.value ?? "") != "1" { figures.click() }
        foreground()
        let mode = app.radioButtons.matching(NSPredicate(format: "label == %@ OR title == %@ OR identifier == %@", "Forecast", "Forecast", "Forecast")).firstMatch
        guard mode.waitForExistence(timeout: 10) else {
            print("ROGERNET_PLAYERS_TREE " + Data(app.debugDescription.utf8).base64EncodedString())
            XCTFail("Missing available Forecast mode after enabling stick figures"); return
        }
        mode.click()
        app.typeKey(.rightArrow, modifierFlags: [])
        app.typeKey(.rightArrow, modifierFlags: [])
        try capture("Players inspector")
        foreground()
        let speed = app.popUpButtons["Playback speed"]
        XCTAssertTrue(speed.exists, "Playback speed needs a native pop-up role.")
        if speed.exists {
            speed.click()
            let quarter = app.menuItems.matching(NSPredicate(format: "label == %@", "Quarter speed")).firstMatch
            XCTAssertTrue(quarter.waitForExistence(timeout: 3), "The quarter-speed option needs a spoken name.")
            if quarter.exists { quarter.click() } else { app.typeKey(.escape, modifierFlags: []) }
        }
        for subject in ["Near player in video", "Far player in video"] {
            XCTAssertTrue(app.images[subject].exists, "Missing image role for \(subject)")
        }
        let timeline = app.sliders["Video timeline"]
        XCTAssertTrue(timeline.exists, "Time navigation needs a slider role.")
        if timeline.exists {
            timeline.click()
            let original = String(describing: timeline.value)
            timeline.typeKey(.rightArrow, modifierFlags: [])
            let changed = expectation(for: NSPredicate { _, _ in
                String(describing: timeline.value) != original
            }, evaluatedWith: timeline)
            wait(for: [changed], timeout: 4)
        }
        // The outer process returns failure on any finding after all screenshots are preserved.
        // Avoid an unrelated XCTest desktop snapshot of other open apps when recording findings.
        XCTAssertEqual(screens.count, 3)
    }
}
