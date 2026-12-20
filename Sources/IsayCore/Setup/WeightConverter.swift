import Accelerate
import Foundation

/// Converts the original 32-bit checkpoints into the single half-precision file
/// that `Weights` maps at run time.
enum WeightConverter {
    static func convert(zipVoice: URL, vocos: URL, to output: URL) throws {
        let voiceFile = try MappedFile(url: zipVoice)
        let vocoder = try TorchCheckpoint(url: vocos)
        var tensors = try safetensors(voiceFile, name: zipVoice.path)
        for (name, tensor) in vocoder.tensors where name.hasPrefix("backbone.") || name.hasPrefix("head.") {
            // The window is computed at run time.
            if name != "head.istft.window" { tensors[name] = tensor }
        }
        try withExtendedLifetime((voiceFile, vocoder)) { try write(tensors, to: output) }
    }

    private static func safetensors(_ file: MappedFile, name: String) throws -> [String: StoredTensor] {
        let invalid = IsayError("\(name) is not a valid safetensors file")
        guard file.count > 8 else { throw invalid }
        let headerCount = Int(file.load(UInt64.self, at: 0))
        guard headerCount > 0, headerCount < file.count - 8 else { throw invalid }
        let header = try JSONSerialization.jsonObject(with: Data(bytes: file.base + 8, count: headerCount))
        var result: [String: StoredTensor] = [:]
        for (name, value) in header as? [String: Any] ?? [:] where name != "__metadata__" {
            guard let entry = value as? [String: Any], entry["dtype"] as? String == "F32",
                let shape = entry["shape"] as? [Int], let offsets = entry["data_offsets"] as? [Int],
                offsets.count == 2, offsets[1] - offsets[0] == shape.reduce(4, *),
                8 + headerCount + offsets[1] <= file.count, (8 + headerCount + offsets[0]) % 4 == 0
            else { throw invalid }
            let start = (file.base + 8 + headerCount + offsets[0]).assumingMemoryBound(to: Float.self)
            result[name] = StoredTensor(
                shape: shape, values: UnsafeBufferPointer(start: start, count: shape.reduce(1, *)))
        }
        return result
    }

    private static func write(_ tensors: [String: StoredTensor], to output: URL) throws {
        let names = tensors.keys.sorted()
        var header: [String: Any] = [:]
        var offset = 0
        for name in names {
            let tensor = tensors[name]!
            let byteCount = tensor.values.count * 2
            header[name] = [
                "dtype": "F16", "shape": outputShape(name, tensor.shape),
                "data_offsets": [offset, offset + byteCount],
            ]
            offset += byteCount
        }
        var json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        // Start the data on a page boundary so that Metal can use the mapped pages.
        let page = Int(getpagesize())
        json.append(Data(repeating: UInt8(ascii: " "), count: page - (8 + json.count) % page))

        FileManager.default.createFile(atPath: output.path, contents: nil)
        let handle = try FileHandle(forWritingTo: output)
        defer { try? handle.close() }
        try withUnsafeBytes(of: UInt64(json.count).littleEndian) { try handle.write(contentsOf: Data($0)) }
        try handle.write(contentsOf: json)
        for name in names {
            let tensor = tensors[name]!
            let values = isConvolution(name, tensor.shape) ? transposed(tensor) : Array(tensor.values)
            try halfPrecision(values).withUnsafeBytes { try handle.write(contentsOf: Data($0)) }
        }
    }

    /// PyTorch keeps Conv1d weights as [out, in, width]; MLX expects [out, width, in].
    private static func isConvolution(_ name: String, _ shape: [Int]) -> Bool {
        shape.count == 3 && name.hasSuffix(".weight")
    }

    private static func outputShape(_ name: String, _ shape: [Int]) -> [Int] {
        isConvolution(name, shape) ? [shape[0], shape[2], shape[1]] : shape
    }

    private static func transposed(_ tensor: StoredTensor) -> [Float] {
        let (outputs, inputs, width) = (tensor.shape[0], tensor.shape[1], tensor.shape[2])
        var result = [Float](repeating: 0, count: tensor.values.count)
        for output in 0..<outputs {
            let start = output * inputs * width
            vDSP_mtrans(
                tensor.values.baseAddress! + start, 1, &result[start], 1, vDSP_Length(width),
                vDSP_Length(inputs))
        }
        return result
    }

    private static func halfPrecision(_ values: [Float]) throws -> [Float16] {
        guard values.allSatisfy({ abs($0) < 65504 }) else {
            throw IsayError("a weight does not fit in half precision")
        }
        return values.map { Float16($0) }
    }
}
