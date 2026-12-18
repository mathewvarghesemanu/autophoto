// swift-tools-version:5.10
import PackageDescription

let package = Package(
    name: "AutoPhoto",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(name: "AutoPhoto", path: "Sources/AutoPhoto")
    ]
)
