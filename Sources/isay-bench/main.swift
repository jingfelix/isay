import Foundation
import IsayCore
import MLX

// Development tool: numerical comparison with reference tensors, symbol dumps for
// comparing the text frontend, and memory and speed measurements.

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("isay-bench: \(message)\n".utf8))
    exit(1)
}

func option(_ name: String, default value: String? = nil) -> String {
    if let index = CommandLine.arguments.firstIndex(of: "--" + name), index + 1 < CommandLine.arguments.count {
        return CommandLine.arguments[index + 1]
    }
    guard let value else { fail("--\(name) is required") }
    return value
}

func mebibytes(_ bytes: UInt64) -> Double { (Double(bytes) / 1_048_576 * 10).rounded() / 10 }

func printJSON(_ value: Any) throws {
    let data = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .withoutEscapingSlashes])
    print(String(decoding: data, as: UTF8.self))
}

/// Relative RMS error of each stage against arrays exported by scripts/export_reference.py.
func compare(files: ModelFiles, fixture: URL) throws {
    struct Entry: Decodable { let shape: [Int] }
    struct Inputs: Decodable {
        let arrays: [String: Entry]
        let sample_rate: Int
        let tokens: [Int32]
        let prompt_tokens: [Int32]
    }
    let inputs = try JSONDecoder().decode(
        Inputs.self, from: Data(contentsOf: fixture.appendingPathComponent("arrays.json")))
    func floats(_ name: String) throws -> [Float] {
        try Data(contentsOf: fixture.appendingPathComponent(name + ".f32")).withUnsafeBytes {
            Array($0.bindMemory(to: Float.self))
        }
    }
    func array(_ name: String) throws -> MLXArray {
        guard let shape = inputs.arrays[name]?.shape else { fail("missing \(name)") }
        return MLXArray(try floats(name), shape)
    }
    func report(_ name: String, _ actual: [Float]) throws {
        let expected = try floats(name)
        guard actual.count == expected.count else { fail("\(name): \(actual.count) values, expected \(expected.count)") }
        let error = zip(actual, expected).reduce(0.0) { $0 + pow(Double($1.0) - Double($1.1), 2) }
        let norm = expected.reduce(0.0) { $0 + Double($1) * Double($1) }
        print(name.padding(toLength: 20, withPad: " ", startingAt: 0), String(format: "%.3e", (error / norm).squareRoot()))
    }
    func report(_ name: String, _ actual: MLXArray) throws {
        try report(name, actual.asType(.float32).asArray(Float.self))
    }

    var wave = AudioFeatures.resample(try floats("raw_audio"), from: inputs.sample_rate)
    try report("resampled_audio", wave)
    let rms = (wave.reduce(Float(0)) { $0 + $1 * $1 } / Float(wave.count)).squareRoot()
    if rms < 0.1 { wave = wave.map { $0 * 0.1 / rms } }
    try report("prompt_features", try AudioFeatures.logMel(wave).map { $0 * 0.1 })

    let weights = try Weights(url: files.weights)
    let model = try ZipVoice(weights)
    let vocoder = try Vocos(weights)
    let prompt = try array("prompt_features")
    let noise = try array("initial_noise")
    let expectedText = try array("text_condition")
    let text = try model.textCondition(
        tokens: inputs.prompt_tokens + inputs.tokens, padding: 0, frames: noise.dim(0))
    try report("text_condition", text)
    let sampled = try model.solve(noise: noise, text: text, promptFeatures: prompt, steps: 4)
    try report("sampled_features", sampled)
    _ = expectedText
    for size in [91, 96] {
        let condition = concatenated(
            [try array("case\(size)_text"), try array("case\(size)_speech")], axis: 1).asType(.float16)
        try report(
            "case\(size)_velocity",
            try model.velocity(
                try array("case\(size)_x"), condition: condition, time: 0.37, positions: PositionCache(),
                validCount: size - 3))
    }
    let mel = try array("sampled_features")[prompt.dim(0)...] / 0.1
    try report("vocos_waveform", vocoder.decode(mel))
}

/// One JSON string per input line, one JSON array of symbols per output line.
func dumpSymbols(files: ModelFiles) throws {
    let tokenizer = try Tokenizer(tokens: files.tokens, lexicon: files.lexicon, espeakData: files.espeakData)
    while let line = readLine() {
        let text = try JSONDecoder().decode(String.self, from: Data(line.utf8))
        print(String(decoding: try JSONEncoder().encode(tokenizer.symbols(for: text)), as: UTF8.self))
    }
}

func measure(files: ModelFiles) throws {
    func snapshot(_ stage: String, _ extra: [String: Any] = [:]) throws {
        let usage = ProcessMemory.usage()
        try printJSON(
            extra.merging([
                "stage": stage, "footprint_mib": mebibytes(usage.footprint),
                "peak_footprint_mib": mebibytes(usage.peakFootprint),
                "resident_mib": mebibytes(usage.resident),
                "mlx_peak_mib": mebibytes(UInt64(Memory.peakMemory)),
            ]) { first, _ in first })
    }
    let started = Date()
    let engine = try Engine(files: files)
    try snapshot("ready", ["seconds": Date().timeIntervalSince(started)])
    let output = URL(fileURLWithPath: option("output", default: NSTemporaryDirectory()))
    try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
    let short = "你好，这是由 isay 生成的一段语音。"
    let long =
        "这是一次本地语音合成的内存测试。我们使用同一段参考录音，生成一段更长的中文语音，观察模型加载与推理期间的内存占用，并记录输出音频的长度和合成耗时。"
    let runs = Int(option("runs", default: "3")) ?? 3
    let texts = [("short", short, 2), ("long", option("text", default: long), runs)]
    for (name, text, count) in texts {
        for index in 1...max(count, 1) {
            Memory.peakMemory = 0
            let result = try engine.generate(
                GenerationRequest(
                    text: text, reference: option("reference"), referenceText: option("reference-text"),
                    output: output.appendingPathComponent("\(name)_\(index).wav").path))
            try snapshot(
                "\(name)_\(index)",
                ["seconds": (result.elapsedSeconds * 1000).rounded() / 1000, "audio_seconds": result.durationSeconds])
        }
    }
    Thread.sleep(forTimeInterval: 1)
    try snapshot("idle")
}

let files = ModelFiles(root: URL(fileURLWithPath: option("model-dir", default: "models")))
do {
    switch CommandLine.arguments.dropFirst().first {
    case "compare": try compare(files: files, fixture: URL(fileURLWithPath: option("fixture")))
    case "symbols": try dumpSymbols(files: files)
    case "measure": try measure(files: files)
    case "generate":
        _ = try Engine(files: files).generate(
            GenerationRequest(
                text: option("text"), reference: option("reference"),
                referenceText: option("reference-text"), output: option("output")))
    case "setup":
        try Setup(root: files.root, force: CommandLine.arguments.contains("--force")) { print($0) }.run()
    default: fail("usage: isay-bench compare|symbols|measure|generate|setup [--model-dir DIR] …")
    }
} catch {
    fail("\(error)")
}
