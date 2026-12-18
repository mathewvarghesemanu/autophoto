import AppKit
import ImageIO
import SwiftUI

/// Before & After: the camera original next to the developed photo.
/// Follows the most recently finished photo unless the user picks another one.
struct CompareView: View {
    @EnvironmentObject var model: AppModel
    @AppStorage("compareMode") private var mode = "side"

    var body: some View {
        let items = model.comparable
        if let item = model.compareItem {
            VStack(spacing: 8) {
                toolbar(item, items)
                images(item)
                    .padding(.horizontal, 20)
                    .padding(.bottom, 14)
            }
        } else {
            ContentUnavailableView("No photos to compare yet", systemImage: "rectangle.split.2x1",
                                   description: Text("Each photo appears here as soon as it has been processed."))
        }
    }

    @ViewBuilder
    func toolbar(_ item: RecentItem, _ items: [RecentItem]) -> some View {
        let index = items.firstIndex(of: item) ?? 0
        HStack(spacing: 10) {
            Button { model.pickCompare(items[index + 1]) } label: { Image(systemName: "chevron.left") }
                .disabled(index + 1 >= items.count)
                .help("Older photo")
            Button { model.pickCompare(items[index - 1]) } label: { Image(systemName: "chevron.right") }
                .disabled(index == 0)
                .help("Newer photo")
            VStack(alignment: .leading, spacing: 0) {
                Text(item.name).font(.callout.weight(.semibold))
                Text(caption(item)).font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
            Spacer()
            if !model.followLatest {
                Button("Show Latest") { model.followLatest = true }
                    .help("Keep showing each photo as it finishes")
            } else if model.task != nil || model.watcherOn {
                Label("Live", systemImage: "dot.radiowaves.left.and.right")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.green)
                    .help("Shows each photo as soon as it is processed")
            }
            if item.outcome == "edited" {
                Picker("", selection: $mode) {
                    Text("Side by Side").tag("side")
                    Text("Original").tag("before")
                    Text("Edited").tag("after")
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .frame(width: 270)
            }
        }
        .padding(.horizontal, 20)
    }

    @ViewBuilder
    func images(_ item: RecentItem) -> some View {
        if item.outcome != "edited" || item.output == nil {
            // Rejected (or not finished): only the original exists.
            Pane(title: item.outcome == "rejected" ? "Original — rejected" : "Original", path: item.source)
        } else {
            switch mode {
            case "before": Pane(title: "Original", path: item.source)
            case "after": Pane(title: "Edited", path: item.output!)
            default:
                HStack(spacing: 8) {
                    Pane(title: "Original", path: item.source)
                    Pane(title: "Edited", path: item.output!)
                }
            }
        }
    }

    func caption(_ item: RecentItem) -> String {
        switch item.outcome {
        case "rejected": return "Rejected: " + (item.reasons.first ?? "")
        case "edited":
            var parts = [RecentTile.lookName(item.pipeline) + " look"]
            if let f = item.fallback, item.pipeline == "rawtherapee" { parts.append("standard used: \(f)") }
            if let t = item.seconds { parts.append(String(format: "%.1f s", t)) }
            return parts.joined(separator: " · ")
        default: return item.outcome.capitalized
        }
    }
}

private struct Pane: View {
    @EnvironmentObject var model: AppModel
    let title: String
    let path: String

    var body: some View {
        VStack(spacing: 4) {
            PreviewImage(path: path)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(Color.black.opacity(0.85), in: RoundedRectangle(cornerRadius: 8))
                .clipShape(RoundedRectangle(cornerRadius: 8))
                .overlay(alignment: .topTrailing) {
                    Button { model.open(path) } label: {
                        Image(systemName: "arrow.up.left.and.arrow.down.right")
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(.white)
                            .frame(width: 28, height: 28)
                            .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 7))
                    }
                    .buttonStyle(.plain)
                    .padding(8)
                    .help("Open \(title.lowercased()) full size in your default photo app")
                }
                .onTapGesture(count: 2) { model.open(path) }
                .contextMenu {
                    Button("Open") { model.open(path) }
                    Button("Show in Finder") { model.reveal(path) }
                }
                .help("Double-click to open full size")
            Text(title).font(.caption.weight(.medium)).foregroundStyle(.secondary)
        }
    }
}

/// Screen-sized preview via ImageIO (for RAW files this is the camera's embedded preview
/// or a fast decode), with EXIF orientation applied, cached in memory.
struct PreviewImage: View {
    let path: String
    @State private var image: NSImage?
    @State private var failed = false

    private static let cache: NSCache<NSString, NSImage> = {
        let c = NSCache<NSString, NSImage>()
        c.countLimit = 24
        return c
    }()

    var body: some View {
        ZStack {
            if let image {
                Image(nsImage: image).resizable().interpolation(.high).scaledToFit()
            } else if failed {
                Image(systemName: "photo.badge.exclamationmark").font(.largeTitle).foregroundStyle(.secondary)
            } else {
                ProgressView()
            }
        }
        .task(id: path) {
            image = nil
            failed = false
            let key = path as NSString
            if let hit = PreviewImage.cache.object(forKey: key) { image = hit; return }
            let p = path
            let loaded = await Task.detached(priority: .userInitiated) { PreviewImage.load(p) }.value
            if let loaded { PreviewImage.cache.setObject(loaded, forKey: key) }
            image = loaded
            failed = loaded == nil
        }
    }

    nonisolated static func load(_ path: String) -> NSImage? {
        let url = URL(fileURLWithPath: path) as CFURL
        guard let src = CGImageSourceCreateWithURL(url, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: 2400,
            kCGImageSourceShouldCacheImmediately: true,
        ]
        guard let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else { return nil }
        return NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
    }
}
