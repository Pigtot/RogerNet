// Open a static PNG in a native macOS window and reload it when training replaces the file.

import AppKit
import Darwin

struct FileStamp: Equatable {
    let modified: Date
    let inode: NSNumber?
}

@MainActor
final class Preview: NSObject, NSApplicationDelegate {
    private let file: URL
    private let imageView = NSImageView()
    private let waitingLabel = NSTextField(labelWithString: "Waiting for the first training figure…")
    private var stamp: FileStamp?
    private var timer: Timer?
    private var window: NSWindow?

    init(file: URL) {
        self.file = file
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1050, height: 620),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        self.window = window
        window.title = "RogerNet Training Preview"
        window.minSize = NSSize(width: 440, height: 300)
        window.center()

        let content = NSView()
        window.contentView = content
        imageView.imageScaling = .scaleProportionallyUpOrDown
        imageView.translatesAutoresizingMaskIntoConstraints = false
        waitingLabel.translatesAutoresizingMaskIntoConstraints = false
        waitingLabel.textColor = .secondaryLabelColor
        content.addSubview(imageView)
        content.addSubview(waitingLabel)
        NSLayoutConstraint.activate([
            imageView.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            imageView.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            imageView.topAnchor.constraint(equalTo: content.topAnchor),
            imageView.bottomAnchor.constraint(equalTo: content.bottomAnchor),
            waitingLabel.centerXAnchor.constraint(equalTo: content.centerXAnchor),
            waitingLabel.centerYAnchor.constraint(equalTo: content.centerYAnchor),
        ])

        refresh()
        let timer = Timer(timeInterval: 1, target: self, selector: #selector(refresh), userInfo: nil, repeats: true)
        self.timer = timer
        RunLoop.main.add(timer, forMode: .common)
        window.makeKeyAndOrderFront(nil)
        NSApplication.shared.activate(ignoringOtherApps: true)
    }

    @objc private func refresh() {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: file.path),
              let modified = attrs[.modificationDate] as? Date else { return }
        let current = FileStamp(modified: modified, inode: attrs[.systemFileNumber] as? NSNumber)
        // Reading bytes rather than an image path avoids AppKit's named-image cache.
        guard current != stamp, let bytes = try? Data(contentsOf: file),
              let image = NSImage(data: bytes) else { return }
        imageView.image = image
        waitingLabel.isHidden = true
        stamp = current
        print("Displayed \(file.lastPathComponent)")
        fflush(nil)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    func applicationWillTerminate(_ notification: Notification) {
        timer?.invalidate()
    }
}

guard CommandLine.arguments.count == 2 else {
    FileHandle.standardError.write(Data("Usage: swift scripts/live_preview.swift PATH_TO_PNG\n".utf8))
    exit(2)
}

MainActor.assumeIsolated {
    let app = NSApplication.shared
    let preview = Preview(file: URL(fileURLWithPath: CommandLine.arguments[1]))
    app.delegate = preview
    app.setActivationPolicy(.regular)
    withExtendedLifetime(preview) { app.run() }
}
