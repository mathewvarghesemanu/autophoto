import Foundation

// MARK: - JSON from `autophoto app get|set|status`

struct Settings: Decodable, Equatable {
    var configPath: String
    var exists: Bool
    var error: String?
    var sources: [String]
    var editedDir: String?
    var rejectedDir: String?
    var cullingEnabled: Bool
    var strictness: String
    var enhancementEnabled: Bool
    var profile: String
    var profiles: [String]
    var semanticEnabled: Bool
    var missing: [String]?
}

struct RecentItem: Decodable, Identifiable, Equatable {
    var source: String
    var output: String?
    var outcome: String          // edited | rejected | failed | pending | processing
    var updatedAt: Double?
    var seconds: Double?
    var error: String?
    var pipeline: String?
    var fallback: String?
    var reasons: [String]

    var id: String { source + "|" + String(updatedAt ?? 0) }
    var name: String { (source as NSString).lastPathComponent }
}

struct WorkProgress: Decodable, Equatable {
    var phase: String          // idle | scanning | checking | developing
    var done: Int
    var total: Int
    var current: [String]
    var pid: Int32
    var updatedAt: Double

    /// Written by a process that is still alive (a stale file from a crash is ignored).
    static func read(_ path: String) -> WorkProgress? {
        guard let data = FileManager.default.contents(atPath: path) else { return nil }
        let dec = JSONDecoder()
        dec.keyDecodingStrategy = .convertFromSnakeCase
        guard let p = try? dec.decode(WorkProgress.self, from: data), kill(p.pid, 0) == 0 else { return nil }
        return p
    }
}

struct Status: Decodable, Equatable {
    var configured: Bool
    var agentInstalled: Bool
    var agentLoaded: Bool
    var running: Bool
    var pid: String?
    var recent: [RecentItem]
    var counts: [String: Int]
    var problems: [String]
    var logPath: String?
    var progressPath: String?
}

/// `autophoto app tools`: do the external programs run?
struct Tools: Decodable, Equatable {
    var rawtherapee: String?
    var rawtherapeeError: String?
    var rawtherapeePath: String
    var exiftool: String?
    var exiftoolError: String?
}

struct ErrorReply: Decodable {
    var error: String
}

struct CLIError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

// MARK: - Running the Python CLI

/// Runs `python -m autophoto -c CONFIG ...` with the engine inside the app, or a project's virtualenv.
struct CLI {
    /// Same default as the CLI; AUTOPHOTO_CONFIG overrides it (as it does for the CLI).
    static let configPath = ProcessInfo.processInfo.environment["AUTOPHOTO_CONFIG"]
        ?? ("~/.config/autophoto/config.yaml" as NSString).expandingTildeInPath

    /// The Python that ships in AutoPhoto.app; nil in a `--dev` build.
    static let bundledPython: URL? = {
        guard let url = Bundle.main.resourceURL?.appendingPathComponent("engine/python/bin/python3.12"),
              FileManager.default.isExecutableFile(atPath: url.path) else { return nil }
        return url
    }()

    let python: URL

    /// A project folder, when one was chosen, wins over the built-in engine.
    init(projectPath: String?) {
        if projectPath == nil, let bundled = CLI.bundledPython {
            python = bundled
        } else {
            python = URL(fileURLWithPath: projectPath ?? "/nonexistent").appendingPathComponent(".venv/bin/python")
        }
    }

    var isInstalled: Bool { FileManager.default.isExecutableFile(atPath: python.path) }

    func makeProcess(_ args: [String]) -> Process {
        let p = Process()
        p.executableURL = python
        p.arguments = ["-m", "autophoto", "-c", CLI.configPath] + args
        p.currentDirectoryURL = FileManager.default.homeDirectoryForCurrentUser
        var env = ProcessInfo.processInfo.environment
        // Apps launched from Finder get a minimal PATH: exiftool and friends live in Homebrew.
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONNOUSERSITE"] = "1"
        // Writing .pyc files into the app would break its code signature.
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONHOME"] = nil
        env["PYTHONPATH"] = nil
        env["LANG"] = "en_US.UTF-8"
        p.environment = env
        return p
    }

    /// Run to completion and capture stdout (stderr is discarded: it carries logs).
    func capture(_ args: [String]) async throws -> (status: Int32, stdout: Data) {
        let p = makeProcess(args)
        let out = Pipe()
        p.standardOutput = out
        p.standardError = FileHandle.nullDevice
        return try await withCheckedThrowingContinuation { cont in
            p.terminationHandler = { proc in
                let data = out.fileHandleForReading.readDataToEndOfFile()
                cont.resume(returning: (proc.terminationStatus, data))
            }
            do { try p.run() } catch { cont.resume(throwing: error) }
        }
    }

    func json<T: Decodable>(_ type: T.Type, _ args: [String]) async throws -> T {
        let (status, data) = try await capture(args)
        let dec = JSONDecoder()
        dec.keyDecodingStrategy = .convertFromSnakeCase
        if status != 0 {
            let msg = (try? dec.decode(ErrorReply.self, from: data))?.error
                ?? String(data: data, encoding: .utf8) ?? "autophoto exited with status \(status)"
            throw CLIError(message: msg)
        }
        do {
            return try dec.decode(T.self, from: data)
        } catch {
            throw CLIError(message: "Unexpected answer from autophoto: \(String(data: data, encoding: .utf8)?.prefix(300) ?? "")")
        }
    }

    /// Start a long-running command, delivering output line by line on the main queue.
    func stream(_ args: [String], onLine: @escaping (String) -> Void,
                onExit: @escaping (Int32) -> Void) throws -> Process {
        let p = makeProcess(args)
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        let buffer = LineBuffer()
        pipe.fileHandleForReading.readabilityHandler = { h in
            let data = h.availableData
            if data.isEmpty { h.readabilityHandler = nil; return }
            for line in buffer.append(data) {
                DispatchQueue.main.async { onLine(line) }
            }
        }
        p.terminationHandler = { proc in
            pipe.fileHandleForReading.readabilityHandler = nil
            let rest = pipe.fileHandleForReading.readDataToEndOfFile()
            let lines = buffer.append(rest) + buffer.flush()
            DispatchQueue.main.async {
                lines.forEach(onLine)
                onExit(proc.terminationStatus)
            }
        }
        try p.run()
        return p
    }
}

final class LineBuffer: @unchecked Sendable {
    private var pending = Data()
    private let lock = NSLock()

    func append(_ data: Data) -> [String] {
        lock.lock(); defer { lock.unlock() }
        pending.append(data)
        var lines: [String] = []
        while let nl = pending.firstIndex(of: 0x0A) {
            let line = pending[pending.startIndex..<nl]
            lines.append(String(decoding: line, as: UTF8.self))
            pending.removeSubrange(pending.startIndex...nl)
        }
        return lines
    }

    func flush() -> [String] {
        lock.lock(); defer { lock.unlock() }
        guard !pending.isEmpty else { return [] }
        let s = String(decoding: pending, as: UTF8.self)
        pending.removeAll()
        return [s]
    }
}

// MARK: - Log lines

struct LogLine: Identifiable, Equatable {
    enum Level { case info, warning, error, plain }
    let id = UUID()
    let time: String
    let level: Level
    let text: String

    /// Third-party chatter (mediapipe/TensorFlow Lite/OpenMP) that says nothing about photographs.
    static func isNoise(_ raw: String) -> Bool {
        // autophoto's own log lines start with a timestamp, so bare "INFO: " is always a library.
        let noisy = ["W0000 ", "I0000 ", "INFO: ", "WARNING: All log messages",
                     "OMP: Info", "[ WARN", "E0000 "]
        return raw.trimmingCharacters(in: .whitespaces).isEmpty || noisy.contains { raw.hasPrefix($0) }
    }

    private static let pattern = try! NSRegularExpression(
        pattern: #"^\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d),\d+ (\w+) \S+ \S+: (.*)$"#)

    /// `scan --dry-run` ends with a Python dict of counts; say it in words.
    static func friendlySummary(_ raw: String) -> String? {
        guard raw.hasPrefix("{'to_process'") else { return nil }
        func n(_ key: String) -> Int {
            guard let r = raw.range(of: "'\(key)': ") else { return 0 }
            return Int(raw[r.upperBound...].prefix { $0.isNumber }) ?? 0
        }
        let reject = n("would_reject")
        var parts = ["\(n("to_process") - reject) to develop", "\(reject) to reject", "\(n("already_done")) already done"]
        if n("unsettled") > 0 { parts.append("\(n("unsettled")) still copying") }
        if n("failed_permanently") > 0 { parts.append("\(n("failed_permanently")) failed before") }
        return "Preview: " + parts.joined(separator: ", ")
    }

    init(raw: String, home: String = NSHomeDirectory()) {
        let raw = LogLine.friendlySummary(raw) ?? raw
        let ns = raw as NSString
        if let m = LogLine.pattern.firstMatch(in: raw, range: NSRange(location: 0, length: ns.length)) {
            time = ns.substring(with: m.range(at: 1))
            switch ns.substring(with: m.range(at: 2)) {
            case "WARNING": level = .warning
            case "ERROR", "CRITICAL": level = .error
            default: level = .info
            }
            text = ns.substring(with: m.range(at: 3)).replacingOccurrences(of: home, with: "~")
        } else {
            time = ""
            level = raw.hasPrefix("would REJECT") || raw.contains("error") ? .warning : .plain
            text = raw.replacingOccurrences(of: home, with: "~")
        }
    }
}
