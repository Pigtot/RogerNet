// Check the public, import-first review workflow and capture the actual native viewer.
import AppKit
import SwiftUI
import ScreenCaptureKit

// ScreenCaptureKit captures the whole window even on a smaller display.
// Avoid AppKit shrinking only its height to fit below the menu bar.
private final class CaptureWindow: NSWindow {
    override func constrainFrameRect(_ frameRect: NSRect, to screen: NSScreen?) -> NSRect {
        frameRect
    }
}

@main @MainActor enum CheckStoreImport {
    static func wait(_ studio: Studio, _ action: String, until valid: () -> Bool) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(15))
        while !valid() {
            if let error = studio.error { throw StudioError(error) }
            guard ContinuousClock.now < deadline else { throw StudioError("Timed out during " + action) }
            try await Task.sleep(for: .milliseconds(15))
        }
    }

    static func main() async throws {
        let args = CommandLine.arguments
        guard args.count == 4 else { throw StudioError("Pass a public .app, the licensed vina.mp4 fixture and a screenshot path.") }
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        app.finishLaunching()
        app.activate()
        let resources = URL(fileURLWithPath: args[1]).appendingPathComponent("Contents/Resources")
        let movie = URL(fileURLWithPath: args[2])
        let output = URL(fileURLWithPath: args[3])
        let studio = Studio(resources: resources, rememberWorkspace: false)
        let methods: [BallMethod] = [.transformer, .gru, .pinn]
        guard studio.clips.isEmpty, studio.availableMethods == methods, studio.usesSpecialist, studio.hasPoseModel,
              movie.lastPathComponent == "vina.mp4" else { throw StudioError("Expected an empty public library, five models and the credited test movie.") }

        let window = CaptureWindow(contentRect: NSRect(x: -4000, y: 100, width: 1280, height: 800),
                              styleMask: [.titled, .resizable], backing: .buffered, defer: false)
        let host = NSHostingView(rootView: StudioView(studio: studio))
        host.sizingOptions = []
        window.contentView = host
        window.appearance = NSAppearance(named: .darkAqua)
        window.setFrame(NSRect(x: 0, y: 0, width: 1280, height: 800), display: true)
        window.center()
        window.ignoresMouseEvents = true
        window.orderBack(nil)
        defer { window.orderOut(nil) }
        let stem = movie.deletingPathExtension()
        studio.open(urls: [movie, stem.appendingPathExtension("roger.json"), stem.appendingPathExtension("players.json")])
        try await wait(studio, "Finder import") { studio.ready && !studio.isSeeking && studio.clip?.url == movie }
        studio.setUseReviewedMarks(true)
        studio.lead = 1
        studio.setComparison(true)
        studio.seek(4)
        try await wait(studio, "comparison from four seconds") {
            abs(studio.time - 4) < 0.001 && !studio.isSeeking && studio.pausedFrame != nil &&
            methods.allSatisfy { studio.path(for: $0).last?.horizon == 1 }
        }
        studio.hold()
        guard studio.targetTime == 5 && studio.targetMark == nil else { throw StudioError("Forecast or premature target mark.") }
        studio.viewTargetFrame()
        try await wait(studio, "held forecast at the target frame") {
            studio.frozen != nil && studio.targetMark != nil && studio.pausedFrame != nil && !studio.isSeeking
        }
        for method in methods {
            guard let endpoint = studio.path(for: method).last, let miss = studio.miss(of: endpoint), miss.isFinite else {
                throw StudioError("A held model lacked a measurable error.")
            }
            print("\(method.rawValue) missed by \(String(format: "%.1f", miss)) px.")
        }
        window.setFrame(NSRect(origin: window.frame.origin, size: NSSize(width: 1440, height: 900)), display: true)
        window.center()
        try await Task.sleep(for: .milliseconds(300))
        host.layoutSubtreeIfNeeded()
        host.displayIfNeeded()
        guard #available(macOS 14.4, *) else { throw StudioError("Capturing this test window requires macOS 14.4.") }
        let content = try await SCShareableContent.currentProcess
        guard let capture = content.windows.first(where: { $0.windowID == UInt32(window.windowNumber) }) else {
            throw StudioError("The test window is unavailable for capture.")
        }
        guard abs(capture.frame.width / capture.frame.height - 1.6) < 0.002 else {
            throw StudioError("The screenshot window must have a native 16:10 aspect ratio. Got \(capture.frame).")
        }
        let options = SCStreamConfiguration()
        options.width = Int(capture.frame.width.rounded()) * 2
        options.height = Int(capture.frame.height.rounded()) * 2
        options.ignoreShadowsSingleWindow = true
        options.showsCursor = false
        print("Window area \(window.frame), capture area \(capture.frame), output pixels \(options.width) × \(options.height)")
        let cg = try await SCScreenshotManager.captureImage(contentFilter: SCContentFilter(desktopIndependentWindow: capture), configuration: options)
        guard let ctx = CGContext(data: nil, width: 2560, height: 1600, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        else { throw StudioError("Could not access the captured pixels.") }
        let rect = CGRect(x: 0, y: 0, width: 2560, height: 1600)
        ctx.setFillColor(NSColor.black.cgColor)
        ctx.fill(rect)
        ctx.draw(cg, in: rect)
        guard let bitmap = ctx.makeImage(),
              let png = NSBitmapImageRep(cgImage: bitmap).representation(using: .png, properties: [:])
        else { throw StudioError("Could not encode the native screenshot.") }
        try png.write(to: output, options: .atomic)
        print("Verified public import, five models, exact pinned target and the three observed errors. Captured the native 2560 × 1600 view.")
    }
}
