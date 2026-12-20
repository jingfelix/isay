import Foundation

/// The user asked for help instead of running a command.
struct HelpRequested: Error {}

/// Command-line options in the style of Go's `flag` package, which earlier versions
/// used: `-name` and `--name` are equal, values may follow `=`, and the first
/// argument that is not an option ends them.
struct ParsedOptions {
    private var values: [String: String] = [:]
    let positional: [String]

    init(
        _ arguments: [String], values valueNames: Set<String>, flags: Set<String>,
        aliases: [String: String] = [:]
    ) throws {
        var index = 0
        while index < arguments.count {
            let argument = arguments[index]
            guard argument.hasPrefix("-"), argument != "-" else { break }
            index += 1
            if argument == "--" { break }
            let parts = argument.drop { $0 == "-" }
                .split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
            let written = parts.first.map(String.init) ?? ""
            let name = aliases[written] ?? written
            if flags.contains(name) {
                values[name] = parts.count > 1 ? String(parts[1]) : "true"
            } else if valueNames.contains(name) {
                if parts.count > 1 {
                    values[name] = String(parts[1])
                } else {
                    guard index < arguments.count else { throw IsayError("\(argument) needs a value") }
                    values[name] = arguments[index]
                    index += 1
                }
            } else if name == "h" || name == "help" {
                throw HelpRequested()
            } else {
                throw IsayError("unknown option \(argument); see `isay help`")
            }
        }
        positional = Array(arguments[index...])
    }

    func string(_ name: String) -> String? { values[name] }

    func flag(_ name: String) throws -> Bool {
        switch values[name]?.lowercased() {
        case nil, "false", "0", "f": return false
        case "true", "1", "t": return true
        default: throw IsayError("--\(name) must be true or false")
        }
    }

    func integer(_ name: String, default value: Int) throws -> Int {
        guard let text = values[name] else { return value }
        guard let result = Int(text) else { throw IsayError("--\(name) must be a whole number") }
        return result
    }

    func number(_ name: String, default value: Double) throws -> Double {
        guard let text = values[name] else { return value }
        guard let result = Double(text), result.isFinite else { throw IsayError("--\(name) must be a number") }
        return result
    }

    /// A duration such as `10s`, `1m30s` or `500ms`.
    func duration(_ name: String) throws -> TimeInterval? {
        guard let text = values[name] else { return nil }
        let units: [(String, Double)] = [("ms", 0.001), ("s", 1), ("m", 60), ("h", 3600)]
        var rest = text[...]
        var total = 0.0
        repeat {
            let digits = rest.prefix { $0.isASCII && ($0.isNumber || $0 == ".") }
            rest = rest.dropFirst(digits.count)
            guard let value = Double(digits), let unit = units.first(where: { rest.hasPrefix($0.0) }) else {
                throw IsayError("--\(name) must be a duration such as 10s or 1m30s")
            }
            total += value * unit.1
            rest = rest.dropFirst(unit.0.count)
        } while !rest.isEmpty
        guard total > 0 else { throw IsayError("--\(name) must be longer than zero") }
        return total
    }
}

/// The model directory and the options that only mattered to the PyTorch version.
enum SharedOptions {
    static let values: Set<String> = ["model", "model-dir", "provider", "threads"]
    static let flags: Set<String> = ["debug"]

    static func model(_ options: ParsedOptions) throws -> VoiceModelName {
        guard let text = options.string("model") else { return .zipvoice }
        guard let model = VoiceModelName(rawValue: text) else {
            throw IsayError("--model must be \(VoiceModelName.list)")
        }
        return model
    }

    static func modelDirectory(_ options: ParsedOptions) -> URL {
        let fallback = environment("ISAY_MODEL_DIR") ?? "models"
        return URL(fileURLWithPath: options.string("model-dir") ?? fallback)
    }

    static func socketPath(_ options: ParsedOptions) throws -> String {
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        let path =
            options.string("socket") ?? environment("ISAY_SOCKET")
            ?? caches.appendingPathComponent("isay/isay.sock").path
        guard !path.isBlank else { throw IsayError("--socket cannot be empty") }
        return URL(fileURLWithPath: path).path
    }

    /// Keep old command lines working where the result is the same, and say so where it is not.
    static func checkObsolete(_ options: ParsedOptions, warn: (String) -> Void) throws {
        if let provider = options.string("provider"), !["auto", "mps"].contains(provider) {
            throw IsayError("--provider \(provider) is no longer available; isay always uses the Apple GPU")
        }
        for name in ["threads", "debug"] where options.string(name) != nil {
            warn("isay: --\(name) no longer has any effect")
        }
    }

    private static func environment(_ name: String) -> String? {
        ProcessInfo.processInfo.environment[name].flatMap { $0.isBlank ? nil : $0 }
    }
}

struct SynthesisOptions {
    var model: VoiceModelName
    var reference: String
    var referenceText: String
    var text: String
    /// Nil means: play only, and keep no file.
    var output: String?
    var play: Bool
    var steps: Int
    var speed: Double
    var minChars: Int
    var seed: UInt64
    var useDaemon: Bool
    var socketPath: String
    var modelDirectory: URL

    init(_ arguments: [String], warn: (String) -> Void = { _ in }) throws {
        let options = try ParsedOptions(
            arguments,
            values: SharedOptions.values.union([
                "reference", "reference-text", "output", "text", "steps", "speed", "min-chars", "seed", "socket",
            ]),
            flags: SharedOptions.flags.union(["play", "no-daemon"]),
            aliases: ["r": "reference", "o": "output", "p": "play"])
        try SharedOptions.checkObsolete(options, warn: warn)
        model = try SharedOptions.model(options)
        modelDirectory = SharedOptions.modelDirectory(options)
        socketPath = try SharedOptions.socketPath(options)
        useDaemon = try !options.flag("no-daemon")

        reference = options.string("reference") ?? ""
        guard !reference.isBlank else { throw IsayError("--reference is required") }
        var info = stat()
        guard stat(reference, &info) == 0 else { throw IsayError("reference WAV not found: \(reference)") }
        guard info.st_mode & S_IFMT == S_IFREG, info.st_size > 0 else {
            throw IsayError("reference WAV is not a non-empty regular file: \(reference)")
        }
        referenceText = options.string("reference-text") ?? ""
        guard !referenceText.isBlank else {
            throw IsayError("--reference-text is required and must exactly match the reference WAV")
        }

        let written = options.string("text") ?? ""
        if !written.isEmpty, !options.positional.isEmpty {
            throw IsayError("provide text with either --text or positional arguments, not both")
        }
        text = written.isEmpty ? options.positional.joined(separator: " ") : written
        guard !text.isBlank else { throw IsayError("text to synthesize is required") }

        play = try options.flag("play")
        output = options.string("output") ?? (play ? nil : "output.wav")
        if let output, output.isBlank { throw IsayError("--output cannot be empty when provided") }

        // Ignoring these would look as if they had no audible effect.
        for name in ["steps", "speed"] where model == .m5 && options.string(name) != nil {
            throw IsayError("--\(name) is not available with --model m5")
        }
        steps = try options.integer("steps", default: 4)
        guard steps >= 1 else { throw IsayError("--steps must be at least 1") }
        speed = try options.number("speed", default: 1)
        guard speed > 0 else { throw IsayError("--speed must be greater than 0") }
        minChars = try options.integer("min-chars", default: 10)
        guard minChars >= 1 else { throw IsayError("--min-chars must be at least 1") }
        guard let seed = UInt64(options.string("seed") ?? "42") else {
            throw IsayError("--seed must be a whole number that is not negative")
        }
        self.seed = seed
    }
}

struct RecordingOptions {
    var output: URL
    var duration: TimeInterval?
    var sampleRate: Int
    var channels: Int
    var force: Bool

    init(_ arguments: [String], isInteractive: Bool) throws {
        let options = try ParsedOptions(
            arguments, values: ["output", "duration", "sample-rate", "channels"], flags: ["force"],
            aliases: ["o": "output"])
        guard options.positional.isEmpty else { throw IsayError("record accepts no positional arguments") }
        let path = options.string("output") ?? ""
        guard !path.isBlank else { throw IsayError("record requires -o or --output") }
        output = URL(fileURLWithPath: path)
        guard output.pathExtension.lowercased() == "wav" else {
            throw IsayError("recording output must use the .wav extension")
        }
        duration = try options.duration("duration")
        sampleRate = try options.integer("sample-rate", default: 48000)
        guard (8000...192_000).contains(sampleRate) else {
            throw IsayError("--sample-rate must be between 8000 and 192000 Hz")
        }
        channels = try options.integer("channels", default: 1)
        guard (1...2).contains(channels) else { throw IsayError("--channels must be 1 or 2") }
        force = try options.flag("force")
        guard duration != nil || isInteractive else {
            throw IsayError("interactive recording requires a terminal; use --duration when stdin is redirected")
        }
    }
}

extension String {
    var isBlank: Bool { trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
}
