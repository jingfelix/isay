import Accelerate
import Foundation

/// A tensor of a checkpoint whose values are only read when they are written out.
struct SourceTensor {
    let shape: [Int]
    let values: () -> [Float]

    init(shape: [Int], values: @escaping () -> [Float]) {
        self.shape = shape
        self.values = values
    }

    init(_ tensor: StoredTensor) {
        self.init(shape: tensor.shape) { Array(tensor.values) }
    }

    /// PyTorch keeps Conv1d weights as [out, in, width]; MLX expects [out, width, in].
    var convolution: SourceTensor {
        let (outputs, inputs, width) = (shape[0], shape[1], shape[2])
        return SourceTensor(shape: [outputs, width, inputs]) { [values] in
            let source = values()
            var result = [Float](repeating: 0, count: source.count)
            source.withUnsafeBufferPointer { source in
                for output in 0..<outputs {
                    let start = output * inputs * width
                    vDSP_mtrans(
                        source.baseAddress! + start, 1, &result[start], 1, vDSP_Length(width),
                        vDSP_Length(inputs))
                }
            }
            return result
        }
    }

    /// A causal transposed convolution whose kernel covers one or two strides, as a
    /// matrix. It maps an input step, followed by the step before it if the kernel
    /// covers two strides, to all output steps of one stride.
    func upsamplingMatrix(stride: Int) -> SourceTensor {
        let (inputs, outputs, width) = (shape[0], shape[1], shape[2])
        return SourceTensor(shape: [width / stride * inputs, stride * outputs]) { [values] in
            let source = values()
            var result = [Float](repeating: 0, count: source.count)
            for input in 0..<inputs {
                for output in 0..<outputs {
                    for position in 0..<width {
                        let row = position / stride * inputs + input
                        let column = position % stride * outputs + output
                        result[row * stride * outputs + column] =
                            source[(input * outputs + output) * width + position]
                    }
                }
            }
            return result
        }
    }

    /// Several matrices with equal numbers of columns, one above the other.
    static func joined(_ tensors: [SourceTensor]) -> SourceTensor {
        SourceTensor(shape: [tensors.reduce(0) { $0 + $1.shape[0] }] + tensors[0].shape[1...]) {
            tensors.flatMap { $0.values() }
        }
    }

    /// Codebook vectors, which checkpoints keep as running sums and counts.
    static func codebook(sums: SourceTensor, counts: SourceTensor) -> SourceTensor {
        SourceTensor(shape: sums.shape) {
            let (sums, counts, channels) = (sums.values(), counts.values(), sums.shape[1])
            return sums.indices.map { sums[$0] / max(counts[$0 / channels], 1e-5) }
        }
    }
}

/// Converts the original checkpoints into the half-precision files that `Weights`
/// maps at run time.
enum WeightConverter {
    static func convert(zipVoice: URL, vocos: URL, to output: URL) throws {
        let vocoder = try TorchCheckpoint(url: vocos)
        var tensors = try read(zipVoice)
        for (name, tensor) in vocoder.tensors where name.hasPrefix("backbone.") || name.hasPrefix("head.") {
            // The window is computed at run time.
            if name != "head.istft.window" { tensors[name] = SourceTensor(tensor) }
        }
        for (name, tensor) in tensors where tensor.shape.count == 3 && name.hasSuffix(".weight") {
            tensors[name] = tensor.convolution
        }
        try withExtendedLifetime(vocoder) { try write(tensors, to: output) }
    }

    /// Splits the M5 language model into its large text embedding table and the rest.
    static func convert(m5 checkpoint: URL, language: URL, textEmbeddings: URL) throws {
        var tensors = try read(checkpoint)
        guard let embeddings = tensors.removeValue(forKey: "text_embeddings.weight") else {
            throw IsayError("\(checkpoint.path) has no text embeddings")
        }
        try write(["text_embeddings.weight": embeddings], to: textEmbeddings)
        try write(joiningProjections(tensors), to: language)
    }

    /// Splits the speech codec into its two halves and leaves out what M5 does not use.
    static func convert(codec checkpoint: URL, encoder: URL, decoder: URL) throws {
        let source = try read(checkpoint)
        func tensor(_ name: String) throws -> SourceTensor {
            guard let tensor = source[name] else { throw IsayError("\(checkpoint.path) has no \(name)") }
            return tensor
        }
        var (encoderTensors, decoderTensors): ([String: SourceTensor], [String: SourceTensor]) = ([:], [:])
        for (name, tensor) in source where !name.contains(".quantizer.") {
            let converted: SourceTensor
            if name.hasPrefix("decoder."), name.hasSuffix(".0.conv.weight") && name.contains(".upsample.") {
                converted = tensor.upsamplingMatrix(stride: 2)
            } else if name.hasPrefix("decoder."), name.hasSuffix(".block.1.conv.weight") {
                converted = tensor.upsamplingMatrix(stride: tensor.shape[2] / 2)
            } else {
                converted = tensor.shape.count == 3 ? tensor.convolution : tensor
            }
            if name.hasPrefix("encoder.") {
                encoderTensors[name] = converted
            } else {
                decoderTensors[name] = converted
            }
        }
        for (kind, count) in [("semantic", 1), ("acoustic", M5Language.codebooks - 1)] {
            let name = "encoder.quantizer.\(kind)_residual_vector_quantizer"
            encoderTensors[name + ".input_proj.weight"] = try tensor(name + ".input_proj.weight").convolution
            for index in 0..<count {
                let name = name + ".layers.\(index).codebook"
                encoderTensors[name] = .codebook(
                    sums: try tensor(name + ".embed_sum"), counts: try tensor(name + ".cluster_usage"))
            }
        }
        var codebooks: [SourceTensor] = []
        for (kind, count) in [("first", 1), ("rest", M5Language.codebooks - 1)] {
            let name = "decoder.quantizer.rvq_\(kind)"
            decoderTensors[name + ".output_proj.weight"] = try tensor(name + ".output_proj.weight").convolution
            codebooks += try (0..<count).map { index in
                let name = name + ".vq.layers.\(index)._codebook"
                return .codebook(
                    sums: try tensor(name + ".embedding_sum"), counts: try tensor(name + ".cluster_usage"))
            }
        }
        decoderTensors["decoder.quantizer.codebooks"] = .joined(codebooks)
        try write(joiningProjections(encoderTensors), to: encoder)
        try write(joiningProjections(decoderTensors), to: decoder)
    }

    /// Joins the layers of a transformer that read the same input, as
    /// `CausalTransformer` expects.
    private static func joiningProjections(_ tensors: [String: SourceTensor]) -> [String: SourceTensor] {
        var result = tensors
        for (parts, joined) in [
            (["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], "self_attn.qkv_proj"),
            (["mlp.gate_proj", "mlp.up_proj"], "mlp.gate_up_proj"),
        ] {
            for name in tensors.keys where name.hasSuffix(parts[0] + ".weight") {
                let layer = name.dropLast(parts[0].count + 7)
                let sources = parts.compactMap { result.removeValue(forKey: "\(layer)\($0).weight") }
                result["\(layer)\(joined).weight"] = .joined(sources)
            }
        }
        return result
    }

    private static func read(_ url: URL) throws -> [String: SourceTensor] {
        let contents = try SafetensorsFile(url: url)
        return contents.entries.mapValues { entry in
            SourceTensor(shape: entry.shape) { [file = contents.file] in
                let start = file.base + entry.offset
                if entry.type == "F32" {
                    return Array(
                        UnsafeBufferPointer(start: start.assumingMemoryBound(to: Float.self), count: entry.count))
                }
                let halves = UnsafeBufferPointer(
                    start: start.assumingMemoryBound(to: UInt16.self), count: entry.count)
                return entry.type == "BF16"
                    ? halves.map { Float(bitPattern: UInt32($0) << 16) }
                    : halves.map { Float(Float16(bitPattern: $0)) }
            }
        }
    }

    private static func write(_ tensors: [String: SourceTensor], to output: URL) throws {
        let names = tensors.keys.sorted()
        var header: [String: Any] = [:]
        var offset = 0
        for name in names {
            let byteCount = tensors[name]!.shape.reduce(2, *)
            header[name] = [
                "dtype": "F16", "shape": tensors[name]!.shape, "data_offsets": [offset, offset + byteCount],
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
            try autoreleasepool {
                try halfPrecision(tensors[name]!.values()).withUnsafeBytes {
                    try handle.write(contentsOf: Data($0))
                }
            }
        }
    }

    private static func halfPrecision(_ values: [Float]) throws -> [Float16] {
        guard values.allSatisfy({ abs($0) < 65504 }) else {
            throw IsayError("a weight does not fit in half precision")
        }
        return values.map { Float16($0) }
    }
}
