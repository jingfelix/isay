import Foundation

/// Mono samples read from a PCM or floating-point WAV file.
package struct WAVReader {
    package let sampleRate: Int
    package let samples: [Float]

    package init(url: URL) throws {
        let data = try Data(contentsOf: url, options: .alwaysMapped)
        func unsigned(_ offset: Int, _ count: Int) -> Int {
            (0..<count).reduce(0) { $0 | Int(data[data.startIndex + offset + $1]) << (8 * $1) }
        }
        func tag(_ offset: Int) -> String {
            String(decoding: data[(data.startIndex + offset)..<(data.startIndex + offset + 4)], as: UTF8.self)
        }
        guard data.count > 12, tag(0) == "RIFF", tag(8) == "WAVE" else {
            throw IsayError("\(url.path) is not a WAV file")
        }
        var format: (code: Int, channels: Int, rate: Int, bits: Int)?
        var body: Range<Int>?
        var offset = 12
        while offset + 8 <= data.count, body == nil {
            let start = offset + 8
            // Recorders that were interrupted can leave a data size beyond the end.
            let end = min(start + unsigned(offset + 4, 4), data.count)
            switch tag(offset) {
            case "fmt " where end - start >= 16:
                var code = unsigned(start, 2)
                if code == 0xFFFE, end - start >= 26 { code = unsigned(start + 24, 2) }
                format = (code, unsigned(start + 2, 2), unsigned(start + 4, 4), unsigned(start + 14, 2))
            case "data": body = start..<end
            default: break
            }
            offset = end + (end - start) % 2
        }
        guard let format, let body, !body.isEmpty else { throw IsayError("\(url.path) contains no audio") }
        guard format.channels == 1 else { throw IsayError("the reference must be a mono WAV file") }
        guard format.rate > 0 else { throw IsayError("\(url.path) has an invalid sample rate") }

        let bytes = format.bits / 8
        let count = bytes > 0 ? body.count / bytes : 0
        sampleRate = format.rate
        samples = try data.withUnsafeBytes { raw -> [Float] in
            func read<T>(_ type: T.Type, _ convert: (T) -> Float) -> [Float] {
                (0..<count).map {
                    convert(raw.loadUnaligned(fromByteOffset: body.lowerBound + $0 * bytes, as: type))
                }
            }
            switch (format.code, format.bits) {
            case (1, 8): return read(UInt8.self) { (Float($0) - 128) / 128 }
            case (1, 16): return read(Int16.self) { Float($0) / 32768 }
            case (1, 24):
                return (0..<count).map { index in
                    let start = body.lowerBound + index * 3
                    let value = Int32(raw[start]) << 8 | Int32(raw[start + 1]) << 16 | Int32(raw[start + 2]) << 24
                    return Float(value) / 2_147_483_648
                }
            case (1, 32): return read(Int32.self) { Float($0) / 2_147_483_648 }
            case (3, 32): return read(Float.self) { $0 }
            case (3, 64): return read(Double.self) { Float($0) }
            default:
                throw IsayError("unsupported WAV encoding (format \(format.code), \(format.bits) bits)")
            }
        }
    }
}

/// Writes 16-bit mono PCM one chunk at a time, so long texts need no full-length buffer.
final class WAVWriter {
    private let handle: FileHandle
    private let sampleRate: Int
    private(set) var sampleCount = 0

    init(url: URL, sampleRate: Int) throws {
        FileManager.default.createFile(atPath: url.path, contents: nil)
        handle = try FileHandle(forWritingTo: url)
        self.sampleRate = sampleRate
        try handle.write(contentsOf: header())
    }

    func write(_ samples: [Float]) throws {
        let pcm = samples.map { Int16(max(-32768, min(32767, ($0 * 32767).rounded(.toNearestOrEven)))).littleEndian }
        try pcm.withUnsafeBytes { try handle.write(contentsOf: Data($0)) }
        sampleCount += samples.count
    }

    func finish() throws {
        try handle.seek(toOffset: 0)
        try handle.write(contentsOf: header())
        try handle.close()
    }

    private func header() -> Data {
        var data = Data()
        func append(_ text: String) { data.append(contentsOf: text.utf8) }
        func append(_ value: Int, bytes: Int) {
            for index in 0..<bytes { data.append(UInt8(truncatingIfNeeded: value >> (8 * index))) }
        }
        let size = sampleCount * 2
        append("RIFF")
        append(36 + size, bytes: 4)
        append("WAVEfmt ")
        append(16, bytes: 4)
        append(1, bytes: 2)
        append(1, bytes: 2)
        append(sampleRate, bytes: 4)
        append(sampleRate * 2, bytes: 4)
        append(2, bytes: 2)
        append(16, bytes: 2)
        append("data")
        append(size, bytes: 4)
        return data
    }
}
