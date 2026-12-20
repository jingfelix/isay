// swift-tools-version: 5.12
import PackageDescription

let package = Package(
    name: "isay",
    platforms: [.macOS("14.0")],
    products: [
        .executable(name: "isay", targets: ["isay"]),
        .executable(name: "isay-bench", targets: ["isay-bench"]),
    ],
    dependencies: [
        // 0.31.4 is the newest release whose manifest Swift 6.2 can read.
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.31.4"),
        .package(url: "https://github.com/jingfelix/swift-chinese-g2p", from: "0.1.0"),
    ],
    targets: [
        // Sources in vendor/ come from scripts/fetch_espeak.sh.
        .target(
            name: "CEspeak",
            exclude: ["vendor/COPYING", "vendor/REVISION"],
            cSettings: [
                .headerSearchPath("."),
                .headerSearchPath("vendor/include"),
                .headerSearchPath("vendor/include/compat"),
                .headerSearchPath("vendor/espeak"),
                .headerSearchPath("vendor/ucd-include"),
                .define("LIBESPEAK_NG_EXPORT", to: "1"),
                .unsafeFlags(["-w", "-fwrapv"]),
            ]),
        .target(
            name: "IsayCore",
            dependencies: [
                "CEspeak",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "ChineseNumbers", package: "swift-chinese-g2p"),
                .product(name: "Pinyin", package: "swift-chinese-g2p"),
            ]),
        .executableTarget(
            name: "isay",
            dependencies: ["IsayCore"],
            exclude: ["Info.plist"],
            linkerSettings: [
                // macOS reads the microphone usage description from the binary itself.
                .unsafeFlags([
                    "-Xlinker", "-sectcreate", "-Xlinker", "__TEXT", "-Xlinker", "__info_plist",
                    "-Xlinker", "\(Context.packageDirectory)/Sources/isay/Info.plist",
                ])
            ]),
        .executableTarget(
            name: "isay-bench",
            dependencies: ["IsayCore", .product(name: "MLX", package: "mlx-swift")]),
        .testTarget(name: "IsayCoreTests", dependencies: ["IsayCore"]),
    ]
)
