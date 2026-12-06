// Draw camera-aligned player joints and magnify the same poses for frame-by-frame inspection.
import SwiftUI

enum PoseDrawing {
    static let outlineWidth: CGFloat = 3.6, limbWidth: CGFloat = 2
    static let predictedDash: [CGFloat] = [8, 2]

    // Share exactly the same joints and strokes across playback, the paused movie and its loupe.
    static func paths(_ pose: PlayerPose, point: (PlayerPoint) -> CGPoint) -> (limbs: CGPath, dots: CGPath) {
        let limbs = CGMutablePath(), dots = CGMutablePath()
        for (start, end) in PlayerPose.limbs {
            guard let a = pose.joints[start], let b = pose.joints[end] else { continue }
            limbs.move(to: point(a))
            limbs.addLine(to: point(b))
        }
        // At broadcast scale, fifteen outlined dots can obscure the limbs of the far
        // player. Mark just the extremities, leaving the connecting bones legible.
        for name in [PlayerPose.Joint.nose, .leftWrist, .rightWrist, .leftAnkle, .rightAnkle] {
            guard let joint = pose.joints[name] else { continue }
            let p = point(joint), r: CGFloat = name == .nose ? 2.4 : 1.6
            dots.addEllipse(in: CGRect(x: p.x-r, y: p.y-r, width: 2*r, height: 2*r))
        }
        return (limbs, dots)
    }

    static func draw(_ pose: PlayerPose, predicted: Bool, color: Color, in context: GraphicsContext,
                     point: (PlayerPoint) -> CGPoint) {
        let paths = paths(pose, point: point)
        for (width, ink) in [(outlineWidth, Color.black.opacity(0.78)), (limbWidth, color)] {
            context.stroke(Path(paths.limbs), with: .color(ink), style: StrokeStyle(
                lineWidth: width, lineCap: .round, lineJoin: .round, dash: predicted ? predictedDash : []))
        }
        context.fill(Path(paths.dots), with: .color(color))
    }

    struct JointMiss {
        let joint: PlayerPose.Joint
        let forecast, detected: PlayerPoint
        let distance: Double
    }

    static func jointMisses(_ forecast: PlayerPose?, _ observed: PlayerPose?, size: CGSize) -> [JointMiss] {
        PlayerPoseTransformer.joints.compactMap { joint in
            guard let guess = forecast?.joints[joint], let actual = observed?.joints[joint] else { return nil }
            let distance = hypot((guess.x - actual.x) * size.width, (guess.y - actual.y) * size.height)
            return JointMiss(joint: joint, forecast: guess, detected: actual, distance: distance)
        }
    }

    static func drawMiss(_ miss: JointMiss, in context: GraphicsContext, point: (PlayerPoint) -> CGPoint) {
        let predicted = point(miss.forecast), measured = point(miss.detected)
        var segment = Path()
        segment.move(to: measured)
        segment.addLine(to: predicted)
        let ring = RibbonTip.circle.path(at: predicted, radius: 3.5)
        for (width, color) in [(3.5, Color.black.opacity(0.84)), (1.5, Color.white)] {
            context.stroke(segment, with: .color(color), lineWidth: width)
            context.stroke(ring, with: .color(color), lineWidth: width)
        }
        let dot = RibbonTip.circle.path(at: measured, radius: 2.4)
        context.stroke(dot, with: .color(.black), lineWidth: 2.5)
        context.fill(dot, with: .color(.white))
    }

    static func description(_ pose: PlayerPose?) -> String {
        guard let pose else { return "No figure available" }
        var parts = ["\(pose.joints.count) joints"]
        for (side, wrist, shoulder) in [("Left", PlayerPose.Joint.leftWrist, PlayerPose.Joint.leftShoulder),
                                        ("Right", .rightWrist, .rightShoulder)] {
            if let hand = pose.joints[wrist], let top = pose.joints[shoulder] {
                let level = hand.y < top.y ? "above" : "below"
                parts.append("\(side) wrist \(level) shoulder")
            }
        }
        return parts.joined(separator: ". ")
    }
}

struct PoseComparisonGrid: View {
    let current: PlayerPair?
    let predicted: PlayerPair?
    let aspect: CGFloat
    let lead: Double
    var body: some View {
        Grid(horizontalSpacing: 6, verticalSpacing: 6) {
            GridRow {
                Color.clear.frame(width: 29, height: 1)
                heading("Detected", at: current?.t)
                heading("Forecast", at: predicted?.t)
            }.font(.caption.weight(.medium))
            row("Near", current?.nearPose, predicted?.nearPose, PlayerTrailColor.near)
            row("Far", current?.farPose, predicted?.farPose, PlayerTrailColor.far)
        }
        .frame(maxWidth: .infinity)
        Text("Solid limbs are detected. Dashed limbs are predicted. Figures are centered to compare posture. Gaps mark missing joints.")
            .font(.caption).foregroundStyle(Color.primary)
    }

    private func heading(_ name: String, at time: Double?) -> some View {
        VStack(spacing: 2) {
            Text(name)
            if let time {
                Text(StudioClock.time(time, precise: true)).monospacedDigit().foregroundStyle(Color.primary)
            }
        }
    }

    private func row(_ name: String, _ video: PlayerPose?, _ forecast: PlayerPose?, _ color: Color) -> some View {
        // Both cells have the same physical scale in image pixels. Recentring removes court
        // travel from this detail view only. The figures on the movie stay in camera coordinates.
        let boxes = [video, forecast].map { pose -> CGRect? in
            guard let pose else { return nil }
            let coords = pose.joints.values.map { CGPoint(x: $0.x * aspect, y: $0.y) }
            guard let x0 = coords.map(\.x).min(), let x1 = coords.map(\.x).max(),
                  let y0 = coords.map(\.y).min(), let y1 = coords.map(\.y).max() else { return nil }
            return CGRect(x: x0, y: y0, width: x1-x0, height: y1-y0)
        }
        let width = max(0.001, boxes.compactMap { $0?.width }.max() ?? 0)
        let height = max(0.001, boxes.compactMap { $0?.height }.max() ?? 0)
        return GridRow {
            Text(name).font(.caption.weight(.medium)).gridColumnAlignment(.leading)
            cell(video, bounds: boxes[0], width: width, height: height, predicted: false, color: color)
                .accessibilityLabel("\(name) player in video")
            cell(forecast, bounds: boxes[1], width: width, height: height, predicted: true, color: color)
                .accessibilityLabel("\(name) player, predicted \(StudioClock.lead(lead)) seconds ahead")
        }
    }

    private func cell(_ pose: PlayerPose?, bounds: CGRect?, width: CGFloat, height: CGFloat,
                      predicted: Bool, color: Color) -> some View {
        ZStack {
            RoundedRectangle(cornerRadius: 6).fill(Color(white: 0.12))
            if let pose, let bounds {
                Canvas { context, area in
                    let scale = min((area.width-10)/width, (area.height-10)/height)
                    PoseDrawing.draw(pose, predicted: predicted, color: color, in: context) { joint in
                        CGPoint(x: (joint.x * aspect - bounds.midX) * scale + area.width/2,
                                y: (joint.y - bounds.midY) * scale + area.height/2)
                    }
                }
            } else {
                Text("—").foregroundStyle(.white.opacity(0.7))
            }
        }
        .frame(maxWidth: .infinity).frame(height: 70)
        .accessibilityElement(children: .ignore)
        .accessibilityAddTraits(.isImage)
        .accessibilityValue(PoseDrawing.description(pose))
    }
}
