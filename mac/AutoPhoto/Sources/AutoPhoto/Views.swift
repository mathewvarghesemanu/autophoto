import AppKit
import QuickLookThumbnailing
import SwiftUI

extension String {
    var capitalizedFirst: String { prefix(1).uppercased() + dropFirst() }
}

struct ContentView: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        Group {
            if !model.cli.isInstalled {
                SetupView()
            } else if model.needsRawTherapee {
                RawTherapeeSetupView()
            } else if model.status != nil && !model.configured {
                NotSetUpView()
            } else {
                VStack(spacing: 0) {
                    ProblemsView()
                    CompareView().frame(maxHeight: .infinity)
                    Filmstrip()
                    Divider()
                    StatusBar()
                }
            }
        }
        .frame(minWidth: 720, minHeight: 520)
        .navigationTitle("AutoPhoto")
        .toolbar { MainToolbar(model: model) }
        // While the settings sheet is up, it shows the alerts itself.
        .alert("AutoPhoto", isPresented: Binding(get: { model.alert != nil && !model.showSettings },
                                                 set: { if !$0 { model.alert = nil } })) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(model.alert ?? "")
        }
        .sheet(isPresented: $model.showSettings) { SettingsSheet() }
        .onAppear { model.start() }
    }
}

// MARK: - Toolbar

struct MainToolbar: ToolbarContent {
    @ObservedObject var model: AppModel

    var body: some ToolbarContent {
        ToolbarItemGroup(placement: .primaryAction) {
            PrimaryButton()
            WatchSwitch()
            MoreMenu()
            Button { model.showSettings = true } label: { Label("Settings", systemImage: "gearshape") }
                .help("Folders and processing settings (⌘,)")
        }
    }
}

/// Process / Stop / Stop Watching: one button, whatever is going on.
struct PrimaryButton: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        button.labelStyle(.titleAndIcon)
    }

    @ViewBuilder var button: some View {
        if model.isRunningHere && model.watchSwitching == true {
            Button {} label: { Label("Switching to Watch…", systemImage: "arrow.triangle.2.circlepath") }
                .disabled(true)
        } else if model.isRunningHere {
            Button { model.stop() } label: { Label("Stop", systemImage: "stop.fill") }
                .help("Finishes the photos in progress, then stops")
        } else if model.watcherOn || model.watchSwitching == false {
            Button { model.stopWatching() } label: {
                Label(model.watchSwitching == false ? "Stopping…" : "Stop Watching", systemImage: "stop.fill")
            }
            .disabled(model.watchSwitching != nil)
            .help("Stops background processing; photos in progress are finished first")
        } else {
            Button { model.processNow() } label: { Label("Process New Photos", systemImage: "play.fill") }
                .disabled(!model.configured)
                .help("Develop or reject every new photo in the camera folder (⌘R)")
        }
    }
}

struct WatchSwitch: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        HStack(spacing: 6) {
            Text(model.watchSwitching == true ? "Starting…" : "Watch")
                .font(.callout)
                .foregroundStyle(.secondary)
            Toggle("Watch automatically", isOn: Binding(get: { model.watchSwitching ?? model.watcherOn },
                                                        set: { model.setWatching($0) }))
                .toggleStyle(.switch)
                .controlSize(.small)
                .labelsHidden()
                // Switching on during a manual run hands over to the watcher.
                .disabled(!model.configured || model.watchSwitching != nil
                          || (model.isRunningHere && model.task == "Preview"))
        }
        .padding(.horizontal, 4)
        .help("Process new photos automatically in the background, also after login")
    }
}

struct MoreMenu: View {
    @EnvironmentObject var model: AppModel
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        Menu {
            Button("Preview New Photos") { model.preview(); openWindow(id: "activity") }
                .disabled(!model.configured || model.isRunningHere)
            Button("Retry Failed Photos") { model.retryFailed() }
                .disabled(!model.configured || model.isRunningHere || model.watcherOn)
            Button("Re-develop Photos Made With Other Settings") { model.redevelopOutdated() }
                .disabled(!model.configured || model.isRunningHere || model.watcherOn)
            Divider()
            Button("Activity Log") { openWindow(id: "activity") }
            Button("Open Edited Folder") { model.openFolder(model.path(.edited)) }
                .disabled(model.path(.edited) == nil)
            Button("Open Rejected Folder") { model.openFolder(model.path(.rejected)) }
                .disabled(model.path(.rejected) == nil)
        } label: {
            Label("More", systemImage: "ellipsis.circle")
        }
        .help("More actions")
    }
}

// MARK: - Not set up

/// Shown behind the settings sheet until all three folders are chosen.
struct NotSetUpView: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        ContentUnavailableView {
            Label("Choose your folders", systemImage: "folder.badge.gearshape")
        } description: {
            Text("AutoPhoto needs a camera folder, and folders for edited and rejected photos.")
        } actions: {
            Button("Open Settings") { model.showSettings = true }
                .buttonStyle(.borderedProminent)
        }
    }
}

struct ProblemsView: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        let problems = (model.configured ? model.status?.problems ?? [] : [])
            + [model.settings?.error].compactMap { $0 }
        if !problems.isEmpty {
            VStack(alignment: .leading, spacing: 4) {
                ForEach(problems, id: \.self) { p in
                    Label(p, systemImage: "exclamationmark.triangle.fill")
                        .foregroundStyle(.orange)
                        .font(.callout)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 16)
            .padding(.vertical, 8)
            .background(.orange.opacity(0.1))
        }
    }
}

// MARK: - Settings (a sheet inside the main window)

struct SettingsSheet: View {
    @EnvironmentObject var model: AppModel
    /// Fixed when the sheet opens, so the welcome stays while folders are being chosen.
    @State private var firstRun = false

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    if firstRun {
                        HStack(spacing: 14) {
                            Image(nsImage: NSApp.applicationIconImage).resizable().frame(width: 52, height: 52)
                            VStack(alignment: .leading, spacing: 3) {
                                Text("Welcome to AutoPhoto").font(.title2.weight(.semibold))
                                Text("Choose where your photos come from and where they should go. "
                                     + "Everything else can stay as it is.")
                                    .foregroundStyle(.secondary)
                            }
                        }
                    }
                    FoldersCard()
                    OptionsCard()
                }
                .padding(24)
            }
            Divider()
            HStack {
                if !model.configured {
                    Text(missingText).font(.callout).foregroundStyle(.secondary)
                }
                Spacer()
                if model.configured {
                    Button("Done") { model.showSettings = false }
                        .keyboardShortcut(.defaultAction)
                        .buttonStyle(.borderedProminent)
                } else {
                    Button("Later") { model.showSettings = false }
                        .keyboardShortcut(.cancelAction)
                }
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 12)
        }
        .frame(width: 700, height: 560)
        .onAppear { firstRun = !model.configured }
        .alert("AutoPhoto", isPresented: Binding(get: { model.alert != nil }, set: { if !$0 { model.alert = nil } })) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(model.alert ?? "")
        }
    }

    var missingText: String {
        let missing = model.settings?.missing ?? []
        return missing.isEmpty ? "" : "Still to choose: " + missing.joined(separator: ", ")
    }
}

// MARK: - Folders

struct Card<Content: View>: View {
    let title: String
    var showTitle = true
    @ViewBuilder var content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if showTitle { Text(title).font(.headline) }
            VStack(alignment: .leading, spacing: 0) { content }
                .padding(.vertical, 4)
                .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(.separator.opacity(0.6)))
        }
    }
}

struct FoldersCard: View {
    @EnvironmentObject var model: AppModel
    var showTitle = true

    var body: some View {
        Card(title: "Folders", showTitle: showTitle) {
            FolderRow(folder: .camera, title: "Camera folder", symbol: "camera",
                      hint: "Where new photos arrive. Originals are never changed.")
            Divider().padding(.leading, 52)
            FolderRow(folder: .edited, title: "Edited photos", symbol: "photo.on.rectangle.angled",
                      hint: "Developed full-resolution JPEGs.")
            Divider().padding(.leading, 52)
            FolderRow(folder: .rejected, title: "Rejected photos", symbol: "xmark.bin",
                      hint: "Untouched copies of blurry, shaken or blank shots, with the reason.")
        }
    }
}

struct FolderRow: View {
    @EnvironmentObject var model: AppModel
    let folder: AppModel.Folder
    let title: String
    let symbol: String
    let hint: String

    var body: some View {
        let path = model.path(folder)
        HStack(spacing: 12) {
            Image(systemName: symbol)
                .font(.title3)
                .foregroundStyle(.tint)
                .frame(width: 28)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.body.weight(.medium))
                if let path {
                    Text((path as NSString).abbreviatingWithTildeInPath)
                        .font(.callout.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .help(path)
                } else {
                    Text(hint).font(.callout).foregroundStyle(.secondary)
                }
            }
            Spacer()
            if path != nil {
                Button {
                    model.openFolder(path)
                } label: {
                    Image(systemName: "folder")
                }
                .buttonStyle(.borderless)
                .help("Open in Finder")
            }
            Button(path == nil ? "Choose…" : "Change…") { model.choose(folder) }
                .disabled(model.busySaving || model.isRunningHere)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
    }
}

// MARK: - Options

struct OptionsCard: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        if let s = model.settings {
            Card(title: "Processing") {
                OptionRow(title: "Reject failed shots",
                          detail: "Only clear technical failures; anything doubtful is kept.") {
                    Picker("", selection: Binding(
                        get: { s.cullingEnabled ? s.strictness : "off" },
                        set: { v in
                            model.save(v == "off" ? ["culling_enabled": false]
                                                  : ["culling_enabled": true, "strictness": v])
                        })) {
                        Text("Off").tag("off")
                        Text("Conservative").tag("conservative")
                        Text("Balanced").tag("balanced")
                        Text("Aggressive").tag("aggressive")
                    }
                    .pickerStyle(.segmented)
                    .frame(width: 360)
                }
                Divider().padding(.leading, 12)
                OptionRow(title: "Look",
                          detail: lookDetail(s)) {
                    Picker("", selection: Binding(
                        get: { s.enhancementEnabled ? s.profile : "baseline" },
                        set: { v in
                            model.save(v == "baseline" ? ["enhancement_enabled": false]
                                                       : ["enhancement_enabled": true, "profile": v])
                        })) {
                        Text("Standard").tag("baseline")
                        ForEach(orderedProfiles(s.profiles), id: \.self) { p in
                            Text(p.capitalized).tag(p)
                        }
                    }
                    .pickerStyle(.segmented)
                    .frame(width: 360)
                }
                Divider().padding(.leading, 12)
                OptionRow(title: "Captions and keywords",
                          detail: "Local Inkling 2 mini (Ollama) describes each photo. Adds about 8 s per photo.") {
                    Toggle("", isOn: Binding(get: { s.semanticEnabled },
                                             set: { model.save(["semantic_enabled": $0]) }))
                        .toggleStyle(.switch)
                        .disabled(!s.enhancementEnabled)
                }
            }
            .disabled(model.busySaving || model.isRunningHere)
        }
    }

    /// Built-in looks from mildest to strongest, then any custom profiles.
    func orderedProfiles(_ all: [String]) -> [String] {
        let builtin = ["subtle", "natural", "deep"]
        return builtin.filter(all.contains) + all.filter { !builtin.contains($0) && $0 != "baseline" }.sorted()
    }

    func lookDetail(_ s: Settings) -> String {
        let p = s.enhancementEnabled ? s.profile : "baseline"
        return switch p {
        case "baseline": "RawTherapee's camera-matched development."
        case "natural": "Learned colour and tone with protected shadows. Recommended."
        case "subtle": "A lighter version of Natural."
        case "deep": "Full learned look with deep blacks; dark scenes fall back to Standard."
        default: "Custom profile from your config file."
        }
    }
}

struct OptionRow<Control: View>: View {
    let title: String
    let detail: String
    @ViewBuilder var control: Control

    var body: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.body.weight(.medium))
                Text(detail).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 16)
            control
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
    }
}

// MARK: - Status bar

/// What is happening right now, and on which file.
struct StatusBar: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        HStack(spacing: 10) {
            icon
            Text(headline).font(.callout.weight(.medium)).lineLimit(1)
            if let files = fileText {
                Text(files)
                    .font(.callout.monospaced())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .help(model.progress?.current.joined(separator: "\n") ?? "")
            }
            Spacer(minLength: 12)
            if let p = model.progress, p.phase != "idle", p.phase != "scanning", p.total > 0 {
                ProgressView(value: Double(min(p.done, p.total)), total: Double(p.total))
                    .frame(width: 160)
                Text("\(min(p.done, p.total)) of \(p.total)")
                    .font(.callout.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .frame(minWidth: 70, alignment: .trailing)
            } else {
                Text(counts).font(.callout.monospacedDigit()).foregroundStyle(.secondary).lineLimit(1)
            }
        }
        .padding(.horizontal, 14)
        .frame(height: 30)
        .background(.bar)
    }

    var busy: Bool {
        (model.progress.map { $0.phase != "idle" } ?? false) || model.task != nil || model.watchSwitching != nil
    }

    @ViewBuilder var icon: some View {
        if busy {
            ProgressView().controlSize(.small).scaleEffect(0.6).frame(width: 14, height: 14)
        } else {
            Circle().fill(model.watcherOn ? Color.green : Color.secondary.opacity(0.5)).frame(width: 8, height: 8)
                .frame(width: 14)
        }
    }

    var headline: String {
        switch model.progress?.phase {
        case "scanning": return "Looking for new photos…"
        case "checking": return "Checking for failed shots"
        case "developing": return "Developing"
        default: break
        }
        if model.watchSwitching == false { return "Stopping automatic watching…" }
        if model.watchSwitching == true { return "Starting automatic watching…" }
        if let t = model.task { return t == "Preview" ? "Preparing preview…" : "Starting…" }
        if model.watcherOn { return "Watching for new photos" }
        return model.configured ? "Idle" : "Choose your folders to get started"
    }

    var fileText: String? {
        guard let cur = model.progress?.current, let first = cur.first, model.progress?.phase != "idle" else { return nil }
        let name = (first as NSString).lastPathComponent
        return cur.count > 1 ? "\(name) + \(cur.count - 1) more" : name
    }

    var counts: String {
        let c = model.status?.counts ?? [:]
        var parts = ["\(c["edited"] ?? 0) edited", "\(c["rejected"] ?? 0) rejected"]
        if let w = c["pending"], w > 0 { parts.append("\(w) waiting") }
        if let f = c["failed"], f > 0 { parts.append("\(f) failed") }
        return parts.joined(separator: " · ")
    }
}

// MARK: - Filmstrip

/// Processed photos, newest first; click one to compare it.
struct Filmstrip: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        let items = model.comparable
        if !items.isEmpty {
            Divider()
            ScrollView(.horizontal, showsIndicators: false) {
                LazyHStack(spacing: 8) {
                    ForEach(items) { item in
                        RecentTile(item: item, selected: item.id == model.compareItem?.id)
                    }
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 10)
            }
            .frame(height: 92)
        }
    }
}

struct RecentTile: View {
    @EnvironmentObject var model: AppModel
    let item: RecentItem
    var selected = false

    var body: some View {
        Thumbnail(path: item.output ?? item.source)
            .frame(width: 106, height: 72)
            .clipShape(RoundedRectangle(cornerRadius: 5))
            .overlay(alignment: .topTrailing) { badge.padding(4) }
            .overlay(RoundedRectangle(cornerRadius: 5)
                .strokeBorder(selected ? Color.accentColor : .clear, lineWidth: 2.5))
            .opacity(item.outcome == "rejected" ? 0.65 : 1)
        .help(item.name + " — " + subtitle + "\n" + tooltip)
        .contentShape(Rectangle())
        .onTapGesture { model.pickCompare(item) }
        .contextMenu {
            if let out = item.output {
                Button("Open") { model.open(out) }
                Button("Show in Finder") { model.reveal(out) }
            }
            Button("Show Original in Finder") { model.reveal(item.source) }
        }
    }

    @ViewBuilder var badge: some View {
        switch item.outcome {
        case "edited":
            Image(systemName: "checkmark.circle.fill").foregroundStyle(.white, .green)
        case "rejected":
            Image(systemName: "xmark.circle.fill").foregroundStyle(.white, .red)
        case "failed":
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.white, .orange)
        default:
            Image(systemName: "clock.fill").foregroundStyle(.white, .blue)
        }
    }

    var subtitle: String {
        switch item.outcome {
        case "rejected":
            // "no sharp region anywhere (peak detail 0.0002, …)" -> the plain-language part
            let r = item.reasons.first ?? "Rejected"
            return String(r.split(separator: "(", maxSplits: 1).first ?? Substring(r))
                .trimmingCharacters(in: .whitespaces).capitalizedFirst
        case "failed", "pending": return item.error ?? item.outcome.capitalized
        case "edited":
            var s = RecentTile.lookName(item.pipeline)
            if let t = item.seconds { s += String(format: " · %.1f s", t) }
            return s
        default: return item.outcome.capitalized
        }
    }

    var tooltip: String {
        var lines = [item.source]
        lines += item.reasons
        if let f = item.fallback { lines.append("Standard look used: \(f)") }
        if let e = item.error { lines.append(e) }
        return lines.joined(separator: "\n")
    }

    static func lookName(_ pipeline: String?) -> String {
        guard let p = pipeline, let colon = p.lastIndex(of: ":"), p.contains("+") else { return "Standard" }
        return String(p[p.index(after: colon)...]).capitalized
    }
}

/// Finder-quality thumbnails (JPEG or RAW) from Quick Look, cached in memory.
struct Thumbnail: View {
    let path: String
    @State private var image: NSImage?

    private static let cache = NSCache<NSString, NSImage>()

    var body: some View {
        // The rectangle takes the tile's size; the image fills it and is clipped to it.
        Rectangle()
            .fill(Color.black.opacity(0.06))
            .overlay {
                if let image {
                    Image(nsImage: image).resizable().scaledToFill()
                } else {
                    Image(systemName: "photo").foregroundStyle(.tertiary)
                }
            }
            .clipped()
            .task(id: path) { await load() }
    }

    private func load() async {
        if let hit = Thumbnail.cache.object(forKey: path as NSString) { image = hit; return }
        guard FileManager.default.fileExists(atPath: path) else { return }
        let req = QLThumbnailGenerator.Request(fileAt: URL(fileURLWithPath: path), size: CGSize(width: 200, height: 140),
                                               scale: 2, representationTypes: .thumbnail)
        if let rep = try? await QLThumbnailGenerator.shared.generateBestRepresentation(for: req) {
            Thumbnail.cache.setObject(rep.nsImage, forKey: path as NSString)
            image = rep.nsImage
        }
    }
}

struct ActivityWindow: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        ActivityLog()
            .padding(.top, 10)
            .frame(minWidth: 560, minHeight: 320)
            .toolbar {
                Button("Clear") { model.log.removeAll() }.disabled(model.log.isEmpty)
            }
    }
}

struct ActivityLog: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        if model.log.isEmpty {
            ContentUnavailableView("Nothing yet", systemImage: "text.alignleft",
                                   description: Text("Progress from Process, Preview and the background watcher appears here."))
        } else {
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 2) {
                        ForEach(model.log) { line in
                            HStack(alignment: .firstTextBaseline, spacing: 8) {
                                Text(line.time).foregroundStyle(.tertiary).frame(width: 58, alignment: .leading)
                                Text(line.text).foregroundStyle(color(line.level)).textSelection(.enabled)
                            }
                            .font(.system(.caption, design: .monospaced))
                            .id(line.id)
                        }
                    }
                    .padding(.horizontal, 20)
                    .padding(.bottom, 12)
                }
                .onChange(of: model.log.last?.id) { _, id in
                    if let id { proxy.scrollTo(id, anchor: .bottom) }
                }
                .onAppear { if let id = model.log.last?.id { proxy.scrollTo(id, anchor: .bottom) } }
            }
        }
    }

    func color(_ l: LogLine.Level) -> Color {
        switch l {
        case .warning: .orange
        case .error: .red
        case .info, .plain: .primary
        }
    }
}

// MARK: - Setup

struct SetupView: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        VStack(spacing: 16) {
            Image(nsImage: NSApp.applicationIconImage).resizable().frame(width: 96, height: 96)
            Text("AutoPhoto needs its engine").font(.title2.weight(.semibold))
            Text("Couldn't find the autophoto project at\n\(((model.projectPath ?? "(none chosen)") as NSString).abbreviatingWithTildeInPath)\n\nChoose the project folder. It must contain a .venv created with `uv sync --extra neural`.")
                .multilineTextAlignment(.center)
                .foregroundStyle(.secondary)
            Button("Choose Project Folder…") { model.chooseProject() }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
            if CLI.bundledPython != nil {
                Button("Use Built-in Engine") { model.useBuiltInEngine() }
            }
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

/// RawTherapee is the one program AutoPhoto does not include: the user installs it from its makers.
struct RawTherapeeSetupView: View {
    @EnvironmentObject var model: AppModel
    @State private var copied = false

    static let website = URL(string: "https://rawtherapee.com/downloads/")!
    static let command = "brew install --cask rawtherapee"

    var body: some View {
        ScrollView {
            VStack(spacing: 18) {
                Image(nsImage: NSApp.applicationIconImage).resizable().frame(width: 80, height: 80)
                Text("Install RawTherapee to continue").font(.title2.weight(.semibold))
                Text("AutoPhoto uses RawTherapee, a free RAW photo developer, to process your photos. "
                     + "Install it one of these two ways, then come back here.")
                    .multilineTextAlignment(.center)
                    .foregroundStyle(.secondary)
                Card(title: "From the website") {
                    VStack(alignment: .leading, spacing: 10) {
                        Text("1. Download the macOS version and unzip it.\n"
                             + "2. Open the .dmg file and drag RawTherapee into Applications.\n"
                             + "3. Open RawTherapee once, so macOS can check it.")
                            .fixedSize(horizontal: false, vertical: true)
                        Link("Open rawtherapee.com", destination: Self.website).buttonStyle(.borderedProminent)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(12)
                }
                Card(title: "Or in Terminal, if you use Homebrew") {
                    HStack {
                        Text(Self.command).font(.body.monospaced()).textSelection(.enabled)
                        Spacer()
                        Button(copied ? "Copied" : "Copy") {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(Self.command, forType: .string)
                            copied = true
                        }
                    }
                    .padding(12)
                }
                Text("RawTherapee 5.13 needs macOS 26 or later on Apple Silicon.")
                    .font(.callout).foregroundStyle(.secondary)
                if let error = model.tools?.rawtherapeeError {
                    Text(error).font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
                }
                Button(model.checkingTools ? "Checking…" : "Check Again") { model.recheckTools() }
                    .controlSize(.large)
                    .disabled(model.checkingTools)
            }
            .frame(maxWidth: 520)
            .padding(32)
            .frame(maxWidth: .infinity)
        }
        // Coming back from the installer is the moment to look again.
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            model.recheckTools()
        }
    }
}
