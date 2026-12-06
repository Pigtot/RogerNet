// Draw a real issued forecast on its registered court in a windowless bitmap. No movie image is read.
import CoreText
import ImageIO
import SwiftUI
import UniformTypeIdentifiers

@main enum RenderForecastGradient {
    struct Replay: Decodable {
        struct Issued: Decodable { let tick: Int; let paths: [String:[[Double]]] }
        let movieSHA256: String
        let issued: [Issued]
    }
    struct Registration: Decodable { let sha256: String }
    struct FlightExport: Decodable {
        struct Flight: Decodable {
            let cutoff, estimatedContact: Double
            let curve: [[Double]]
            let remainingTimed, reboundTimed: [[Double]]?
            let landingXY: [Double]?
        }
        let movie: String
        let flights: [Flight]
    }
    struct BounceReview: Decodable {
        struct Mark: Decodable { let estimated_xy_pixels: [Double]; let estimated_contact_seconds, estimated_spatial_uncertainty_px: Double }
        let movie, movie_sha256: String
        let reference: Mark
    }
    static func main() throws {
        let args = CommandLine.arguments
        guard [7,8].contains(args.count), let requested = Double(args[3]), let method = BallMethod(rawValue:args[4]) else {
            throw CocoaError(.fileReadInvalidFileName)
        }
        let sidecar = try Data(contentsOf:URL(fileURLWithPath:args[2]))
        let layout = try JSONDecoder().decode(CourtCorners.self,from:sidecar)
        let movie = try JSONDecoder().decode(Registration.self,from:sidecar)
        let data = try Data(contentsOf:URL(fileURLWithPath:args[1]))
        let time: Double, horizon: Double, issued: [[Double]], review: BounceReview?
        var rebound: [[Double]] = [], landing: [Double]?
        if args.count == 8 {
            let flights = try JSONDecoder().decode(FlightExport.self,from:data)
            let ref = try JSONDecoder().decode(BounceReview.self,from:Data(contentsOf:URL(fileURLWithPath:args[7])))
            guard ref.movie_sha256 == movie.sha256, ref.movie == flights.movie,
                  let flight = flights.flights.first(where:{abs($0.cutoff-requested) < 0.0001}), flight.curve.count == 33 else {
                throw CocoaError(.fileReadCorruptFile)
            }
            time = flight.cutoff
            let lead = flight.estimatedContact-flight.cutoff
            horizon = lead
            issued = flight.remainingTimed ?? flight.curve.enumerated().map { i,p in [lead*Double(i)/Double(flight.curve.count-1),p[0],p[1]] }
            rebound = flight.reboundTimed ?? []
            landing = flight.landingXY
            review = ref
        } else {
            let replay = try JSONDecoder().decode(Replay.self,from:data)
            let tick = Int(requested)
            time = Double(tick)/12
            guard movie.sha256 == replay.movieSHA256,
                  let row = replay.issued.first(where:{$0.tick == tick}), let samples = row.paths[method.rawValue] else {
                throw CocoaError(.fileReadCorruptFile)
            }
            let leads = [0.0]+BallForecaster.forecastHorizons.filter { $0 <= 3 }
            issued = samples.filter { $0.count == 3 && leads.contains($0[0]) }
            guard issued.map({$0[0]}) == leads, issued.last?.first == 3 else { throw CocoaError(.fileReadCorruptFile) }
            horizon = 3
            review = nil
        }
        guard time >= (layout.start ?? 0), time <= (layout.end ?? .infinity),
              let projection = CourtProjection(layout,aspect:1920.0/1080) else { throw CocoaError(.fileReadCorruptFile) }
        let w = 1080, h = 650, scale = 2
        let cg = CGContext(data:nil,width:w*scale,height:h*scale,bitsPerComponent:8,bytesPerRow:0,
                           space:CGColorSpace(name:CGColorSpace.sRGB)!,bitmapInfo:CGImageAlphaInfo.premultipliedLast.rawValue)!
        cg.translateBy(x:0,y:CGFloat(h*scale))
        cg.scaleBy(x:CGFloat(scale),y:-CGFloat(scale))
        func rgb(_ r:CGFloat,_ g:CGFloat,_ b:CGFloat,_ alpha:CGFloat=1) -> CGColor {
            CGColor(srgbRed:r,green:g,blue:b,alpha:alpha)
        }
        let paper = rgb(0.105,0.116,0.135), muted = rgb(0.68,0.71,0.74), white = rgb(0.96,0.96,0.97)
        func text(_ value:String,_ x:CGFloat,_ baseline:CGFloat,_ size:CGFloat,color:CGColor,medium:Bool=false) {
            let font = CTFontCreateWithName((medium ? "HelveticaNeue-Medium":"HelveticaNeue") as CFString,size,nil)
            let attr = NSAttributedString(string:value,attributes:[
                NSAttributedString.Key(kCTFontAttributeName as String):font,
                NSAttributedString.Key(kCTForegroundColorAttributeName as String):color])
            cg.saveGState()
            cg.translateBy(x:x,y:baseline)
            cg.scaleBy(x:1,y:-1)
            cg.textMatrix = .identity
            cg.textPosition = .zero
            CTLineDraw(CTLineCreateWithAttributedString(attr),cg)
            cg.restoreGState()
        }
        cg.setFillColor(paper)
        cg.fill(CGRect(x:0,y:0,width:w,height:h))
        text(review == nil ? "Ball position over three seconds" : "Where will this shot bounce?",32,46,30,color:white,medium:true)
        text(args[5] + "   ·   " + String(format:"Forecast issued at %.2f s",time),32,75,16,color:muted)
        let legend = [RibbonKnot(time:0,point:CGPoint(x:816,y:36)),RibbonKnot(time:horizon,point:CGPoint(x:1037,y:36))]
        ForecastRibbon.paint(legend,smoothed:false,ink:.white,style:.init(horizon:horizon,compact:true),in:cg)
        text("+0 s",814,62,13,color:muted)
        text(String(format:"+%.2g s",horizon/2),904,62,13,color:muted)
        text(String(format:"+%.2g s",horizon),1006,62,13,color:muted)

        let plot = CGRect(x:28,y:100,width:1024,height:475)
        let factor = plot.width/(review == nil ? 1480 : 1700)
        // This view crops the camera plane. The forecast and every court line get the identical transform.
        func screen(_ x:Double,_ y:Double) -> CGPoint {
            CGPoint(x:plot.minX+(x-(review == nil ? 360 : 170))*factor,y:plot.minY+(y-(review == nil ? 250 : 155))*factor)
        }
        func ground(_ x:Double,_ y:Double) -> CGPoint {
            let q = projection.image(.init(x,y,0))!
            return screen(q.x*1920,q.y*1080)
        }
        let courtFill = rgb(0.44,0.47,0.50), line = rgb(0.7,0.72,0.74)
        cg.saveGState()
        let box = CGPath(roundedRect:plot,cornerWidth:10,cornerHeight:10,transform:nil)
        cg.addPath(box); cg.clip()
        cg.setFillColor(rgb(0.35,0.38,0.40)); cg.fill(plot)
        let floor = CGMutablePath()
        floor.move(to:ground(-5.485,-11.885))
        for q in [(5.485,-11.885),(5.485,11.885),(-5.485,11.885)] { floor.addLine(to:ground(q.0,q.1)) }
        floor.closeSubpath()
        cg.setFillColor(courtFill); cg.addPath(floor); cg.fillPath()
        func lineOnCourt(_ a:(Double,Double),_ b:(Double,Double),net:Bool=false) {
            cg.setLineDash(phase:0,lengths:net ? [3,4] : [])
            cg.setStrokeColor(net ? rgb(0.61,0.63,0.64) : line); cg.setLineWidth(net ? 1.1 : 1.3)
            cg.move(to:ground(a.0,a.1)); cg.addLine(to:ground(b.0,b.1)); cg.strokePath()
        }
        for x in [-5.485,-4.115,4.115,5.485] { lineOnCourt((x,-11.885),(x,11.885)) }
        for y in [-11.885,11.885] { lineOnCourt((-5.485,y),(5.485,y)) }
        for y in [-6.4,6.4] { lineOnCourt((-4.115,y),(4.115,y)) }
        lineOnCourt((0,-6.4),(0,6.4))
        lineOnCourt((-5.8,0),(5.8,0),net:true)
        cg.setLineDash(phase:0,lengths:[])
        let points = issued.map { RibbonKnot(time:$0[0],point:screen($0[1],$0[2])) }
        let ink = NSColor(method.trailColor)
        ForecastRibbon.paint(points,smoothed:review == nil,ink:ink,style:.init(horizon:horizon,tip:method.trailTip),in:cg)
        for knot in points.dropFirst().dropLast() where review == nil {
            cg.setFillColor(ForecastRibbon.timeInk(knot.time/horizon)); cg.fillEllipse(in:CGRect(x:knot.point.x-2,y:knot.point.y-2,width:4,height:4))
        }
        let first = points.first!.point, last = landing.map { screen($0[0],$0[1]) } ?? points.last!.point
        if rebound.count > 1 {
            cg.saveGState()
            cg.setLineWidth(2.8); cg.setLineCap(.round); cg.setLineJoin(.round)
            cg.setStrokeColor(CGColor(gray:1,alpha:0.92)); cg.setLineDash(phase:0,lengths:[4,4])
            cg.beginPath()
            for (i, p) in rebound.enumerated() {
                let v = screen(p[1],p[2])
                if i == 0 { cg.move(to:v) } else { cg.addLine(to:v) }
            }
            cg.strokePath(); cg.restoreGState()
        }
        cg.setFillColor(white);cg.fillEllipse(in:CGRect(x:first.x-3,y:first.y-3,width:6,height:6))
        let marker = review == nil ? method.trailTip.path(at:last,radius:6).cgPath : CGPath(ellipseIn:CGRect(x:last.x-7,y:last.y-4,width:14,height:8),transform:nil)
        cg.setStrokeColor(CGColor(gray:0.05,alpha:0.9));cg.setLineWidth(4);cg.addPath(marker);cg.strokePath()
        cg.setStrokeColor(ForecastRibbon.timeInk(1));cg.setLineWidth(2);cg.addPath(marker);cg.strokePath()
        func caption(_ label:String,_ point:CGPoint,width:CGFloat,dy:CGFloat) {
            let x=min(max(plot.minX+3,point.x+8),plot.maxX-width-4), y=min(max(plot.minY+4,point.y+dy),plot.maxY-24)
            let pill=CGRect(x:x,y:y,width:width,height:22)
            cg.setFillColor(rgb(0.07,0.075,0.08,0.86));cg.addPath(CGPath(roundedRect:pill,cornerWidth:4,cornerHeight:4,transform:nil));cg.fillPath()
            text(label,x+6,y+15,12,color:white,medium:true)
        }
        caption("+0 s",first,width:37,dy:4)
        if let review {
            let gt = review.reference.estimated_xy_pixels
            let touch = screen(gt[0],gt[1]), radius = review.reference.estimated_spatial_uncertainty_px*factor
            cg.setStrokeColor(white); cg.setLineWidth(1.15); cg.setLineDash(phase:0,lengths:[2,2])
            cg.strokeEllipse(in:CGRect(x:touch.x-radius,y:touch.y-radius,width:2*radius,height:2*radius))
            cg.setLineDash(phase:0,lengths:[])
            cg.move(to:CGPoint(x:touch.x-3,y:touch.y));cg.addLine(to:CGPoint(x:touch.x+3,y:touch.y))
            cg.move(to:CGPoint(x:touch.x,y:touch.y-3));cg.addLine(to:CGPoint(x:touch.x,y:touch.y+3));cg.strokePath()
            caption(String(format:"Estimated bounce +%.2f s",horizon),last,width:154,dy:8)
            // A real rebound can look very short from the broadcast camera. Enlarge the
            // same coordinates at one common scale, so its angle at impact stays intact.
            if let floor = landing, rebound.count > 1 {
                let inset = CGRect(x:plot.maxX-326, y:plot.minY+15, width:310, height:212)
                cg.setFillColor(rgb(0.10,0.115,0.13,0.96))
                cg.addPath(CGPath(roundedRect:inset,cornerWidth:8,cornerHeight:8,transform:nil)); cg.fillPath()
                text("Bounce detail",inset.minX+14,inset.minY+24,16,color:white,medium:true)
                text("Magnified in the same camera view",inset.minX+14,inset.minY+44,12,color:muted)
                let incoming = issued.filter { $0[0] >= horizon-0.12-1e-9 }
                let coords = incoming + rebound + [[horizon,floor[0],floor[1]]]
                let xs=coords.map{$0[1]}, ys=coords.map{$0[2]}
                let inner=CGRect(x:inset.minX+18,y:inset.minY+54,width:inset.width-36,height:inset.height-69)
                let factor=min((inner.width-12)/max(1,xs.max()!-xs.min()!),(inner.height-12)/max(1,ys.max()!-ys.min()!))
                func zoom(_ x:Double,_ y:Double)->CGPoint {
                    CGPoint(x:inner.midX+(x-(xs.min()!+xs.max()!)/2)*factor,y:inner.midY+(y-(ys.min()!+ys.max()!)/2)*factor)
                }
                let knots=incoming.map{ RibbonKnot(time:$0[0],point:zoom($0[1],$0[2])) }
                ForecastRibbon.paint(knots,smoothed:false,ink:ink,style:.init(horizon:horizon,tip:method.trailTip,compact:true),in:cg)
                cg.setStrokeColor(white); cg.setLineWidth(2.4); cg.setLineCap(.round); cg.setLineDash(phase:0,lengths:[4,3])
                for (i,p) in rebound.enumerated() { if i==0 { cg.move(to:zoom(p[1],p[2])) } else {cg.addLine(to:zoom(p[1],p[2]))} }
                cg.strokePath(); cg.setLineDash(phase:0,lengths:[])
                let at=zoom(floor[0],floor[1])
                cg.setStrokeColor(ForecastRibbon.timeInk(1)); cg.setLineWidth(1.8)
                cg.strokeEllipse(in:CGRect(x:at.x-6,y:at.y-3,width:12,height:6))
                if let entered=incoming.first, let departed=rebound.last {
                    let a=zoom(entered[1],entered[2]), b=zoom(departed[1],departed[2])
                    text("Approach",min(a.x+9,inner.maxX-55),a.y+11,12,color:muted)
                    let labelX=max(inner.minX,b.x-65)
                    text("Rebound",labelX,b.y-5,12,color:white)
                    cg.setStrokeColor(muted); cg.setLineWidth(0.85)
                    cg.move(to:CGPoint(x:labelX+50,y:b.y-8));cg.addLine(to:CGPoint(x:b.x-3,y:b.y-1));cg.strokePath()
                }
            }
        } else { caption("Ball +3 s",last,width:59,dy:-25) }
        cg.restoreGState()
        if let review {
            text(rebound.isEmpty ? "Yellow oval  ·  Estimated first bounce.    White cross and dotted ring  ·  Reviewed contact and its uncertainty." : "Yellow oval  ·  Estimated bounce.     White cross  ·  Reviewed contact.     Dashes  ·  Possible rebound.",32,603,15,color:white)
            let gt = review.reference.estimated_xy_pixels, q = landing ?? Array(issued.last!.dropFirst())
            text(String(format:"At this cutoff the estimate missed the reviewed contact by %.0f px. The review uncertainty is about %.0f px.",
                        hypot(q[0]-gt[0],q[1]-gt[1]),review.reference.estimated_spatial_uncertainty_px),32,630,14,color:muted)
        } else {
            text("The band joins five predicted ball positions. A bounce or another shot can occur between those times.",32,603,15,color:white)
            text(method.rawValue + "   ·   Registered to the match camera   ·   Diagram drawn without broadcast imagery.",32,630,14,color:muted)
        }
        let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath:args[6]) as CFURL,UTType.png.identifier as CFString,1,nil)!
        CGImageDestinationAddImage(dest,cg.makeImage()!,nil)
        guard CGImageDestinationFinalize(dest) else { throw CocoaError(.fileWriteUnknown) }
        print("\(method.rawValue) · \(time)s · \(issued.count) exact issued positions · movie \(movie.sha256)")
    }
}
