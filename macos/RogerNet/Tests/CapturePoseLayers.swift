// Check the committed movie-layer paths against independently mapped source joints at their source PTS.
import AppKit
import QuartzCore

func checkMoviePose(_ pose: PlayerPose?, side: String, lead: Double?, crop: CGRect, size: CGSize,
                    container: CALayer, outline: CAShapeLayer, limbs: CAShapeLayer,
                    dots: CAShapeLayer, label: CATextLayer) -> RawLayerFigure? {
    guard let pose else {
        precondition(container.isHidden, "A missing player left a visible figure")
        return nil
    }
    precondition(!container.isHidden && container.frame == crop && container.masksToBounds)
    precondition(outline.lineWidth == 3.6 && limbs.lineWidth == 2)
    let dash = lead == nil ? [] : [8.0, 2]
    precondition((limbs.lineDashPattern ?? []).map(\.doubleValue) == dash)
    precondition((outline.lineDashPattern ?? []).map(\.doubleValue) == dash)
    let anchors = PlayerPose.limbs.flatMap { a, b -> [PlayerPoint] in
        guard let p = pose.joints[a], let q = pose.joints[b] else { return [] }
        return [p, q]
    }
    var error = 0.0
    func compare(_ p: CGPoint, _ expected: PlayerPoint) {
        let world = container.convert(p, to:container.superlayer)
        let rawX = (world.x - crop.minX) / crop.width
        let rawY = (crop.maxY - world.y) / crop.height
        error = max(error,hypot((rawX - expected.x) * size.width, (rawY - expected.y) * size.height))
    }
    for shape in [outline, limbs] {
        var count = 0
        shape.path?.applyWithBlock { event in
            let e = event.pointee
            precondition(count < anchors.count && e.type == (count.isMultiple(of:2) ? .moveToPoint : .addLineToPoint))
            compare(e.points[0], anchors[count])
            count += 1
        }
        precondition(count == anchors.count, "The committed limb geometry omitted a visible joint")
    }
    let tips = [PlayerPose.Joint.nose, .leftWrist, .rightWrist, .leftAnkle, .rightAnkle].compactMap { key in
        pose.joints[key].map { (point:$0, radius:key == .nose ? 2.4 : 1.6) }
    }
    var circle = CGMutablePath(), dot = 0
    dots.path?.applyWithBlock { event in
        let q = event.pointee
        switch q.type {
        case .moveToPoint: circle = CGMutablePath(); circle.move(to:q.points[0])
        case .addLineToPoint: circle.addLine(to:q.points[0])
        case .addQuadCurveToPoint: circle.addQuadCurve(to:q.points[1], control:q.points[0])
        case .addCurveToPoint: circle.addCurve(to:q.points[2], control1:q.points[0], control2:q.points[1])
        case .closeSubpath:
            circle.closeSubpath()
            let box = circle.boundingBoxOfPath
            precondition(dot < tips.count && abs(box.width - 2*tips[dot].radius) < 1e-5)
            compare(CGPoint(x:box.midX,y:box.midY),tips[dot].point)
            dot += 1
        @unknown default: preconditionFailure("Unexpected joint marker path")
        }
    }
    precondition(dot == tips.count && error < 1e-5, "The committed pose does not fit the source video rectangle")
    if let lead, pose.joints[.nose] != nil || pose.joints[.neck] != nil {
        precondition(!label.isHidden && (label.string as? NSAttributedString)?.string == "\(side) +\(StudioClock.lead(lead)) s")
    } else { precondition(label.isHidden) }
    return RawLayerFigure(fingerprint:rawPoseFingerprint(pose),segments:anchors.count/2,maxGeometryErrorPx:error)
}
