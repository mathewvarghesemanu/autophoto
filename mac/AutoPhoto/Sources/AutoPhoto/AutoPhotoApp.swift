import AppKit
import SwiftUI

@main
struct AutoPhotoApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var delegate
    @StateObject private var model = AppModel()

    var body: some Scene {
        Window("AutoPhoto", id: "main") {
            ContentView().environmentObject(model)
        }
        .defaultSize(width: 1000, height: 760)
        .windowResizability(.contentMinSize)
        .commands {
            CommandGroup(replacing: .newItem) {}
            CommandGroup(replacing: .appSettings) {
                Button("Settings…") { model.showSettings = true }.keyboardShortcut(",")
            }
            CommandGroup(after: .windowArrangement) {
                OpenActivityButton()
            }
            CommandMenu("Photos") {
                Button("Process New Photos") { model.processNow() }
                    .keyboardShortcut("r")
                    .disabled(!model.configured || model.watcherOn || model.isRunningHere)
                Button("Preview") { model.preview() }
                    .keyboardShortcut("p", modifiers: [.command, .shift])
                    .disabled(!model.configured || model.isRunningHere)
                Button(model.watcherOn && !model.isRunningHere ? "Stop Watching" : "Stop") {
                    if model.isRunningHere { model.stop() } else { model.stopWatching() }
                }
                .keyboardShortcut(".")
                .disabled(!model.isRunningHere && !model.watcherOn)
                Divider()
                Button("Use Project Folder… (Developers)") { model.chooseProject() }
                    .disabled(model.isRunningHere)
                if CLI.bundledPython != nil && model.projectPath != nil {
                    Button("Use Built-in Engine") { model.useBuiltInEngine() }
                        .disabled(model.isRunningHere)
                }
            }
        }

        Window("Activity", id: "activity") {
            ActivityWindow().environmentObject(model)
        }
        .defaultSize(width: 760, height: 420)

    }
}

struct OpenActivityButton: View {
    @Environment(\.openWindow) private var openWindow
    var body: some View {
        Button("Activity Log") { openWindow(id: "activity") }.keyboardShortcut("l", modifiers: [.command, .shift])
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}
