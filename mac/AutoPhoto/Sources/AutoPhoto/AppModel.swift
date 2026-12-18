import AppKit
import Foundation

@MainActor
final class AppModel: ObservableObject {
    enum Folder: String, CaseIterable, Identifiable {
        case camera, edited, rejected
        var id: String { rawValue }
    }

    @Published var settings: Settings?
    @Published var status: Status?
    @Published var log: [LogLine] = []
    @Published var task: String?               // label of the command this app is running
    @Published var alert: String?
    @Published var busySaving = false
    @Published var progress: WorkProgress?
    /// The settings sheet in the main window.
    @Published var showSettings = false
    /// Set while the watcher is being switched on or off (launchctl can take a few seconds).
    @Published var watchSwitching: Bool?
    /// Before & After: follow each photo as it finishes, unless the user picked one.
    @Published var followLatest = true
    @Published var compareID: String?
    /// nil: use the engine inside the app.
    @Published var projectPath: String? {
        didSet { UserDefaults.standard.set(projectPath, forKey: "devProjectPath") }
    }
    @Published var tools: Tools?
    @Published var checkingTools = false

    private var process: Process?
    private var timer: Timer?
    private var agentLogOffset: UInt64 = 0
    private var tick = 0
    private var handOverToWatcher = false

    var cli: CLI { CLI(projectPath: projectPath) }
    var isRunningHere: Bool { process != nil }
    var watcherOn: Bool { status?.agentLoaded ?? false }
    var needsRawTherapee: Bool { tools != nil && tools?.rawtherapee == nil }
    var configured: Bool { status?.configured ?? false }

    /// Finished photos, newest first.
    var comparable: [RecentItem] {
        (status?.recent ?? []).filter { $0.outcome == "edited" || $0.outcome == "rejected" }
    }

    var compareItem: RecentItem? {
        let items = comparable
        if followLatest { return items.first }
        return items.first { $0.id == compareID } ?? items.first
    }

    func pickCompare(_ item: RecentItem) {
        compareID = item.id
        followLatest = item.id == comparable.first?.id
    }

    init() {
        let fromBundle = Bundle.main.object(forInfoDictionaryKey: "AutoPhotoProjectPath") as? String
        projectPath = UserDefaults.standard.string(forKey: "devProjectPath") ?? fromBundle
    }

    // MARK: refresh

    func start() {
        Task {
            await reload()
            if !needsRawTherapee { offerFolderSetup() }
            // Launch argument for scripted checks: `-AutoRun process|preview`.
            switch UserDefaults.standard.string(forKey: "AutoRun") {
            case "process": processNow()
            case "preview": preview()
            case "watch": setWatching(true)
            case "settings": showSettings = true
            default: break
            }
            // Scripted check of the hand-over: `-AutoWatchAfter SECONDS`.
            let after = UserDefaults.standard.double(forKey: "AutoWatchAfter")
            if after > 0 {
                try? await Task.sleep(for: .seconds(after))
                setWatching(true)
            }
        }
        timer?.invalidate()
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            Task { @MainActor in
                guard let self else { return }
                self.tick += 1
                self.readProgress()
                // status (recent photos, counts): every 2 s while processing, otherwise every 6 s
                let active = self.task != nil || (self.progress.map { $0.phase != "idle" } ?? false)
                if self.tick % (active ? 2 : 6) == 0 {
                    await self.refreshStatus()
                }
            }
        }
    }

    /// First launch (or folders still missing): start in Settings.
    private func offerFolderSetup() {
        guard cli.isInstalled else { return }
        if !UserDefaults.standard.bool(forKey: "didFirstRun") || (status != nil && !configured) {
            UserDefaults.standard.set(true, forKey: "didFirstRun")
            showSettings = true
        }
    }

    func checkTools() async {
        guard cli.isInstalled, !checkingTools else { return }
        checkingTools = true
        defer { checkingTools = false }
        do { tools = try await cli.json(Tools.self, ["app", "tools"]) } catch { alert = error.localizedDescription }
    }

    /// Setup screen: look again, and move on to the folders once RawTherapee runs.
    func recheckTools() {
        Task {
            await checkTools()
            if !needsRawTherapee { offerFolderSetup() }
        }
    }

    func reload() async {
        guard cli.isInstalled else { settings = nil; status = nil; tools = nil; return }
        await checkTools()
        do {
            settings = try await cli.json(Settings.self, ["app", "get"])
        } catch {
            alert = error.localizedDescription
        }
        await refreshStatus()
    }

    func refreshStatus() async {
        guard cli.isInstalled, !busySaving else { return }
        if let s = try? await cli.json(Status.self, ["app", "status"]) {
            if s != status { status = s }
            if s.agentLoaded && !isRunningHere { tailAgentLog() }
        }
    }

    func readProgress() {
        guard let path = status?.progressPath else { progress = nil; return }
        let p = WorkProgress.read(path)
        if p != progress { progress = p }
    }

    /// While the background watcher is on, its log is the activity feed.
    private func tailAgentLog() {
        guard let path = status?.logPath, let h = FileHandle(forReadingAtPath: path) else { return }
        defer { try? h.close() }
        let size = (try? h.seekToEnd()) ?? 0
        if agentLogOffset == 0 || agentLogOffset > size {
            agentLogOffset = size > 32_768 ? size - 32_768 : 0   // first look: the recent past only
        }
        guard size > agentLogOffset else { return }
        try? h.seek(toOffset: agentLogOffset)
        let data = h.readDataToEndOfFile()
        agentLogOffset = size
        let lines = String(decoding: data, as: UTF8.self).split(separator: "\n", omittingEmptySubsequences: true)
        append(lines.map(String.init))
    }

    private func append(_ raw: [String]) {
        let new = raw.filter { !LogLine.isNoise($0) }.map { LogLine(raw: $0) }
        guard !new.isEmpty else { return }
        log.append(contentsOf: new)
        if log.count > 2000 { log.removeFirst(log.count - 2000) }
    }

    // MARK: settings

    func path(_ f: Folder) -> String? {
        switch f {
        case .camera: return settings?.sources.first
        case .edited: return settings?.editedDir
        case .rejected: return settings?.rejectedDir
        }
    }

    func choose(_ f: Folder) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = f != .camera
        panel.allowsMultipleSelection = false
        panel.prompt = "Choose"
        panel.message = switch f {
        case .camera: "Choose the folder where your camera's photos arrive (for example the SD card's DCIM folder)."
        case .edited: "Choose where developed JPEGs should be saved."
        case .rejected: "Choose where rejected originals should be copied."
        }
        if let current = path(f) { panel.directoryURL = URL(fileURLWithPath: current) }
        guard panel.runModal() == .OK, let url = panel.url else { return }
        let key = switch f {
        case .camera: "sources"
        case .edited: "edited_dir"
        case .rejected: "rejected_dir"
        }
        let value: Any = f == .camera ? [url.path] : url.path
        if f != .camera, path(f) != nil, path(f) != url.path,
           (status?.counts[f == .edited ? "edited" : "rejected"] ?? 0) > 0 {
            let a = NSAlert()
            a.messageText = "Use a new \(f == .edited ? "edited" : "rejected") folder?"
            a.informativeText = "Photos already in the old folder stay there and are not moved. "
                + "The next run puts the camera folder's photos into the new folder, developing them again if needed."
            a.addButton(withTitle: "Use New Folder")
            a.addButton(withTitle: "Cancel")
            guard a.runModal() == .alertFirstButtonReturn else { return }
        }
        save([key: value])
    }

    func save(_ changes: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: changes),
              let json = String(data: data, encoding: .utf8) else { return }
        busySaving = true
        Task {
            do {
                settings = try await cli.json(Settings.self, ["app", "set", json])
            } catch {
                alert = error.localizedDescription
                settings = try? await cli.json(Settings.self, ["app", "get"])
            }
            busySaving = false
            await refreshStatus()
        }
    }

    // MARK: commands

    func run(_ label: String, _ args: [String]) {
        guard process == nil else { return }
        if watcherOn && !args.contains("--dry-run") {
            // The watcher holds the instance lock; a second processor would refuse to start.
            alert = "Automatic watching is on, so new photos are already being processed. Turn it off to run this by hand."
            return
        }
        log.append(LogLine(raw: "▶ \(label)"))
        task = label
        do {
            process = try cli.stream(args, onLine: { [weak self] line in
                self?.append([line])
            }, onExit: { [weak self] code in
                guard let self else { return }
                self.process = nil
                self.task = nil
                var msg = switch code {
                case 0: "✓ \(label) finished"
                case 3: "✗ another autophoto process is running"
                case 15, -15: "■ \(label) stopped"
                default: "✗ \(label) ended with status \(code)"
                }
                if self.handOverToWatcher { msg = "→ Handed over to automatic watching" }
                self.log.append(LogLine(raw: msg))
                if self.handOverToWatcher {
                    // Watch was switched on mid-run: the watcher continues with the next photo.
                    self.handOverToWatcher = false
                    self.watchSwitching = nil
                    self.switchWatching(true)
                } else {
                    Task { await self.refreshStatus() }
                }
            })
        } catch {
            task = nil
            alert = "Could not start autophoto: \(error.localizedDescription)"
        }
    }

    func processNow() {
        followLatest = true      // watch each photo appear as it is processed
        run("Process new photos", ["scan", "--no-wait"])
    }
    func preview() { run("Preview", ["scan", "--dry-run"]) }
    func retryFailed() { run("Retry failed photos", ["reprocess", "--failed"]) }
    func redevelopOutdated() { run("Re-develop with current settings", ["reprocess", "--outdated"]) }

    /// SIGTERM: the CLI finishes photographs in flight, then exits.
    func stop() { process?.terminate() }

    func setWatching(_ on: Bool) {
        guard watchSwitching == nil else { return }
        // The login agent stores this app's path. Opened straight from a download, macOS runs the app
        // from a temporary location that disappears.
        let home = Bundle.main.bundlePath
        if on, projectPath == nil, home.contains("/AppTranslocation/") || home.hasPrefix("/Volumes/") {
            alert = "Move AutoPhoto to your Applications folder and open it from there before turning on Watch."
            return
        }
        if on, process != nil {
            // A manual run holds the lock. Let it finish the photos in progress, then hand over.
            handOverToWatcher = true
            watchSwitching = true
            followLatest = true
            log.append(LogLine(raw: "● Switching to automatic watching after the photos in progress…"))
            process?.terminate()
            return
        }
        guard process == nil else { return }
        switchWatching(on)
    }

    private func switchWatching(_ on: Bool) {
        let args = on ? ["install-launchd", "--load"] : ["uninstall-launchd"]
        if on { followLatest = true }
        watchSwitching = on
        log.append(LogLine(raw: on ? "● Starting automatic watching…"
                                   : "○ Stopping automatic watching (photos in progress are finished first)…"))
        Task {
            do {
                let (code, _) = try await cli.capture(args)
                if code != 0 { alert = "Could not \(on ? "start" : "stop") automatic watching (status \(code))." }
                else { log.append(LogLine(raw: on ? "● Automatic watching on (also starts at login)"
                                                  : "○ Automatic watching off")) }
                agentLogOffset = 0
            } catch {
                alert = error.localizedDescription
            }
            await refreshStatus()
            watchSwitching = nil
            readProgress()
        }
    }

    func stopWatching() { setWatching(false) }

    func reveal(_ path: String?) {
        guard let path else { return }
        if FileManager.default.fileExists(atPath: path) {
            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
        }
    }

    func open(_ path: String?) {
        guard let path else { return }
        NSWorkspace.shared.open(URL(fileURLWithPath: path))
    }

    func openFolder(_ path: String?) {
        guard let path else { return }
        try? FileManager.default.createDirectory(atPath: path, withIntermediateDirectories: true)
        NSWorkspace.shared.open(URL(fileURLWithPath: path))
    }

    func chooseProject() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.message = "Choose the auto photo project folder (the one containing .venv)."
        guard panel.runModal() == .OK, let url = panel.url else { return }
        projectPath = url.path
        Task { await reload() }
    }

    func useBuiltInEngine() {
        projectPath = nil
        Task { await reload() }
    }
}
