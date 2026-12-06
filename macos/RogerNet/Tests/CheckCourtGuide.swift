// Exercise the paused court guide on an independent analytic camera and render it over a real local frame.
import AppKit
import SwiftUI
import simd

@main @MainActor enum CheckCourtGuide {
    struct Catalog: Decodable { let movies: [String: CourtCorners] }
    static func main() throws {
        NSApplication.shared.setActivationPolicy(.prohibited)
        // A straight-on camera has its horizontal vanishing point at infinity.
        // Start with independently known screen coordinates and recover the height.
        let c = SIMD3(0.0, 24, 8), forward = simd_normalize(-c)
        let lateral = SIMD3(1.0, 0, 0), down = simd_cross(lateral, forward)
        func project(_ x: Double, _ y: Double, _ z: Double) -> CGPoint {
            let r = SIMD3(x, y, z) - c
            let k = 1.55 / simd_dot(r, forward)
            return CGPoint(x: 0.5 + k * simd_dot(r, lateral), y: 0.5 + k * (16.0/9) * simd_dot(r, down))
        }
        let p = [(-4.115,-6.4), (4.115,-6.4), (-4.115,6.4), (4.115,6.4)].map { project($0.0,$0.1,0) }
        let layout = CourtCorners(corners: p.map { .init(x: $0.x, y: $0.y) }, serviceLines: true)
        var dated = layout
        dated.referenceTime = 7
        precondition(!dated.available(at: 6.99, sceneStart: 0, duration: 11))
        precondition(dated.available(at: 7, sceneStart: 3, duration: 11))
        precondition(!dated.available(at: 8.1, sceneStart: 8, duration: 11))
        guard let guide = CourtAlignmentGuide(layout, aspect: 16.0/9), guide.lines.count == 5 else { throw StudioError("Missing service boxes") }
        let top = project(0,0,0.914), base = project(0,0,0)
        guard hypot(top.x-guide.top.x, top.y-guide.top.y) < 1e-9, hypot(base.x-guide.base.x, base.y-guide.base.y) < 1e-9,
              guide.top.y < guide.base.y else { throw StudioError("Head-on camera has wrong height or orientation") }
        let a = CommandLine.arguments
        if a.count == 5 {
            let d = try Data(contentsOf: URL(fileURLWithPath: a[1]))
            guard let court = try JSONDecoder().decode(Catalog.self, from: d).movies[a[2]],
                  let frame = NSImage(contentsOfFile: a[3]), let guide = CourtAlignmentGuide(court, aspect: 16.0/9)
            else { throw StudioError("Unable to read the match frame and registration") }
            let overlay = ZStack {
                Image(nsImage: frame).resizable()
                CourtGuideOverlay(guide: guide)
            }.frame(width: 960, height: 540)
            let renderer = ImageRenderer(content: overlay)
            renderer.scale = 1
            guard let image = renderer.cgImage, let data = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])
            else { throw StudioError("Unable to render service boxes and center strap") }
            try data.write(to: URL(fileURLWithPath: a[4]))
        }
        precondition(!NSApplication.shared.windows.contains { $0.isVisible })
        print("Head-on net height and floor passed. No visible windows.")
    }
}
