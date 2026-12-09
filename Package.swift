// swift-tools-version: 6.1
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

// llama.cpp v1.1.0 (stable, 2026-11-26) is the same commit as build tag
// b12774 (17152752); the build tag names the release asset. Rollback:
// b11960 (v0.8.0), release b11960-mtmd, checksum a61165f7...
let llamaVersion = "b12774"
// Custom xcframework built by .github/workflows/build-xcframework.yml with
// llama.cpp's own build-xcframework.sh (iOS device + iOS Simulator + macOS).
// Upstream now builds mtmd (multimodal, for Gemma 4 vision) into the
// framework itself, so the old header/CMake patches are gone; we still host
// our own build because ggml-org's release ships only iOS device + macOS
// slices, and the app's unit tests run on the iOS Simulator.
// Release b12774-mtmd: workflow run 48177353169 at 68244b9, Xcode 26.4.1.
let llamaChecksum = "71522d7e10254608a4dc8f3a6be5fcb347f8aa15273c774a315850136a110e82"

let package = Package(
    name: "swift-llama-cpp",
    platforms: [
        .macOS(.v14),
        .iOS(.v17)
    ],
    products: [
        .library(
            name: "SwiftLlama",
            targets: ["SwiftLlama"]),
    ],
    dependencies: [
    ],
    targets: [
        .target(
            name: "SwiftLlama",
            dependencies: [
                "llama"
            ]
        ),
        .binaryTarget(
            name: "llama",
            url: "https://github.com/Keep-DS/swift-llama-cpp/releases/download/\(llamaVersion)-mtmd/llama-\(llamaVersion)-mtmd-xcframework.zip",
            checksum: llamaChecksum
        ),
        .testTarget(
            name: "SwiftLlamaTests",
            dependencies: ["SwiftLlama"],
            resources: [.copy("Resources")]
        ),
    ]
)
