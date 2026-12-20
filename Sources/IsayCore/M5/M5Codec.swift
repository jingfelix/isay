import Foundation
import MLX

/// The end of every convolution's input, so that a signal can be processed in chunks
/// with the same result as in one piece.
private final class History {
    private var ends: [MLXArray] = []
    private var next = 0

    /// Starts another chunk, which must pass through the same convolutions in the same order.
    func rewind() { next = 0 }

    var arrays: [MLXArray] { ends }

    /// Puts the last `count` steps of the previous chunk, at first zeros, before `x`.
    func extend(_ x: MLXArray, by count: Int) -> MLXArray {
        defer { next += 1 }
        let isFirst = next == ends.count
        let before = isFirst ? MLXArray.zeros([1, count, x.dim(2)], dtype: x.dtype) : ends[next]
        let extended = concatenated([before, x], axis: 1)
        // The multiplication makes a copy, so that the whole chunk can be released.
        let end = extended[0..., (extended.dim(1) - count)...] * 1
        if isFirst { ends.append(end) } else { ends[next] = end }
        return extended
    }
}

/// Convolutions over [1, time, channels] that only look back in time.
private struct CausalConvolution {
    private let kernel: MLXArray
    private let bias: MLXArray?
    private let stride: Int
    private let dilation: Int
    private let groups: Int
    /// Steps before the first one that affect it.
    private var reach: Int { (kernel.dim(1) - 1) * dilation + 1 - stride }

    init(
        _ weights: Weights, _ name: String, stride: Int = 1, dilation: Int = 1, groups: Int = 1
    ) throws {
        kernel = try weights(name + ".conv.weight")
        bias = weights.has(name + ".conv.bias") ? try weights(name + ".conv.bias") : nil
        (self.stride, self.dilation, self.groups) = (stride, dilation, groups)
    }

    /// Convolves a whole signal with padding around it.
    func callAsFunction(_ x: MLXArray, padding mode: PadMode = .constant) -> MLXArray {
        let after = (stride - x.dim(1) % stride) % stride
        return convolve(reach + after > 0 ? padded(x, widths: [0, .init((reach, after)), 0], mode: mode) : x)
    }

    /// Convolves the next chunk of a signal.
    func callAsFunction(_ x: MLXArray, _ history: History) -> MLXArray {
        convolve(reach > 0 ? history.extend(x, by: reach) : x)
    }

    private func convolve(_ x: MLXArray) -> MLXArray {
        let y = conv1d(x, kernel, stride: stride, dilation: dilation, groups: groups)
        return bias.map { y + $0 } ?? y
    }
}

/// A transposed convolution written as a matrix product; see `upsamplingMatrix`.
private struct CausalUpsampling {
    private let matrix: MLXArray
    private let bias: MLXArray

    init(_ weights: Weights, _ name: String) throws {
        matrix = try weights(name + ".conv.weight")
        bias = try weights(name + ".conv.bias")
    }

    func callAsFunction(_ x: MLXArray, _ history: History) -> MLXArray {
        var input = x
        if matrix.dim(0) > x.dim(2) {
            let extended = history.extend(x, by: 1)
            input = concatenated([x, extended[0..., ..<x.dim(1)]], axis: 2)
        }
        return matmul(input, matrix).reshaped(1, -1, bias.dim(0)) + bias
    }
}

/// Turns the reference recording into codes (the Mimi encoder).
package final class M5CodecEncoder {
    /// Samples per frame of 16 codes.
    static let hop = 1920
    private static let convolutionHop = 960
    /// Frames of `convolutionHop` before a chunk that can still affect it.
    private static let context = 4
    private static let chunk = 50

    private let input: CausalConvolution
    private let stages: [(contract: CausalConvolution, expand: CausalConvolution, down: CausalConvolution)]
    private let output: CausalConvolution
    private let transformer: CausalTransformer
    private let downsampling: CausalConvolution
    private let projections: [MLXArray]
    private let codebooks: [MLXArray]

    package init(_ weights: Weights) throws {
        let name = "encoder.encoder.layers."
        input = try CausalConvolution(weights, name + "0")
        stages = try [4, 5, 6, 8].enumerated().map { index, stride in
            (
                try CausalConvolution(weights, name + "\(3 * index + 1).block.1"),
                try CausalConvolution(weights, name + "\(3 * index + 1).block.3"),
                try CausalConvolution(weights, name + "\(3 * index + 3)", stride: stride)
            )
        }
        output = try CausalConvolution(weights, name + "14")
        transformer = try CausalTransformer(
            weights, "encoder.encoder_transformer",
            .init(layers: 8, heads: 8, keyHeads: 8, window: 250, rotary: .init(base: 10000)))
        downsampling = try CausalConvolution(weights, "encoder.downsample", stride: 2)
        projections = try ["semantic", "acoustic"].map {
            try weights("encoder.quantizer.\($0)_residual_vector_quantizer.input_proj.weight")
        }
        codebooks = try (0..<M5Language.codebooks).map {
            $0 == 0
                ? try weights("encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook")
                : try weights("encoder.quantizer.acoustic_residual_vector_quantizer.layers.\($0 - 1).codebook")
        }
    }

    /// Codes shaped [frames, 16] for 24 kHz samples.
    package func encode(_ samples: [Float]) -> MLXArray {
        var chunks: [MLXArray] = []
        let total = (samples.count + Self.convolutionHop - 1) / Self.convolutionHop
        for start in stride(from: 0, to: total, by: Self.chunk) {
            let first = max(0, start - Self.context)
            let end = min(samples.count, (start + Self.chunk) * Self.convolutionHop)
            let features = convolve(
                MLXArray(samples[(first * Self.convolutionHop)..<end]).reshaped(1, -1, 1)
                    .asType(.float16))[0..., (start - first)...]
            eval(features)
            chunks.append(features)
        }
        let features = downsampling(
            transformer(concatenated(chunks, axis: 1)), padding: .edge)
        let codes = quantize(features.squeezed(axis: 0).asType(.float32))
        eval(codes)
        return codes
    }

    private func convolve(_ samples: MLXArray) -> MLXArray {
        var x = input(samples)
        for stage in stages {
            x = x + stage.expand(elu(stage.contract(elu(x))))
            x = stage.down(elu(x))
            asyncEval(x)
        }
        return output(elu(x))
    }

    private func elu(_ x: MLXArray) -> MLXArray { Self.elu(x) }
    private static let elu = compile(shapeless: true) { (x: MLXArray) in
        MLX.where(x .> 0, x, MLX.exp(x.asType(.float32)) - 1).asType(.float16)
    }

    /// The first codebook stands alone; each of the others refines what is left.
    private func quantize(_ x: MLXArray) -> MLXArray {
        func project(_ index: Int) -> MLXArray {
            matmul(x, projections[index].squeezed(axis: 1).transposed().asType(.float32))
        }
        func nearest(_ x: MLXArray, _ codebook: MLXArray) -> MLXArray {
            argMax(matmul(x, codebook.transposed()) - codebook.square().sum(axis: 1) / 2, axis: 1)
        }
        var codes = [nearest(project(0), codebooks[0].asType(.float32))]
        var rest = project(1)
        for codebook in codebooks.dropFirst().map({ $0.asType(.float32) }) {
            codes.append(nearest(rest, codebook))
            rest = rest - codebook[codes.last!]
        }
        return stacked(codes, axis: 1).asType(.int32)
    }
}

/// Turns codes into 24 kHz samples (the decoder of Qwen3-TTS-Tokenizer-12Hz).
package final class M5CodecDecoder {
    /// x + sin²(αx) / β with a learned α and β per channel, stored as logarithms.
    private struct Snake {
        let alpha: MLXArray
        let beta: MLXArray

        init(_ weights: Weights, _ name: String) throws {
            alpha = try weights(name + ".alpha")
            beta = try weights(name + ".beta")
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray { Self.function(x, alpha, beta) }

        private static let function = compile(shapeless: true) {
            (x: MLXArray, alpha: MLXArray, beta: MLXArray) in
            let wide = x.asType(.float32)
            let sine = sin(wide * exp(alpha.asType(.float32)))
            return (wide + sine * sine * exp(-beta.asType(.float32))).asType(.float16)
        }
    }

    private struct Refinement {
        let upsampling: CausalUpsampling
        let mixing: CausalConvolution
        let normWeight, normBias: MLXArray
        let expand, contract: Linear
        let scale: MLXArray

        init(_ weights: Weights, _ name: String) throws {
            upsampling = try CausalUpsampling(weights, name + ".0")
            mixing = try CausalConvolution(weights, name + ".1.dwconv", groups: 1024)
            normWeight = try weights(name + ".1.norm.weight")
            normBias = try weights(name + ".1.norm.bias")
            expand = try Linear(weights, name + ".1.pwconv1")
            contract = try Linear(weights, name + ".1.pwconv2")
            scale = try weights(name + ".1.gamma")
        }

        func callAsFunction(_ x: MLXArray, _ history: History) -> MLXArray {
            let x = upsampling(x, history)
            let y = MLXFast.layerNorm(mixing(x, history), weight: normWeight, bias: normBias, eps: 1e-6)
            return x + contract(Kernels.gelu(expand(y))) * scale
        }
    }

    private struct Stage {
        struct Unit {
            let first, second: Snake
            let dilated, pointwise: CausalConvolution
        }

        let activation: Snake
        let upsampling: CausalUpsampling
        let units: [Unit]

        init(_ weights: Weights, _ name: String) throws {
            activation = try Snake(weights, name + ".block.0")
            upsampling = try CausalUpsampling(weights, name + ".block.1")
            units = try [1, 3, 9].enumerated().map { index, dilation in
                let name = name + ".block.\(index + 2)"
                return Unit(
                    first: try Snake(weights, name + ".act1"), second: try Snake(weights, name + ".act2"),
                    dilated: try CausalConvolution(weights, name + ".conv1", dilation: dilation),
                    pointwise: try CausalConvolution(weights, name + ".conv2"))
            }
        }

        func callAsFunction(_ x: MLXArray, _ history: History) -> MLXArray {
            var x = upsampling(activation(x), history)
            for unit in units {
                x = x + unit.pointwise(unit.second(unit.dilated(unit.first(x), history)), history)
                asyncEval(x)
            }
            return x
        }
    }

    /// The convolutions after the transformer look back 9.4 frames.
    private static let context = 10
    /// Frames for one pass through the convolutions, which need most of the memory.
    private static let chunk = 8

    private let codebooks: MLXArray
    private let projections: [MLXArray]
    private let offsets = MLXArray((0..<Int32(M5Language.codebooks)).map { $0 * 2048 })
    private let input: CausalConvolution
    private let transformerInput, transformerOutput: Linear
    private let transformer: CausalTransformer
    private let refinements: [Refinement]
    private let expansion: CausalConvolution
    private let stages: [Stage]
    private let activation: Snake
    private let output: CausalConvolution

    package init(_ weights: Weights) throws {
        codebooks = try weights("decoder.quantizer.codebooks")
        projections = try ["first", "rest"].map {
            try weights("decoder.quantizer.rvq_\($0).output_proj.weight").squeezed(axis: 1).transposed()
        }
        input = try CausalConvolution(weights, "decoder.pre_conv")
        transformerInput = try Linear(weights, "decoder.pre_transformer.input_proj")
        transformerOutput = try Linear(weights, "decoder.pre_transformer.output_proj")
        transformer = try CausalTransformer(
            weights, "decoder.pre_transformer",
            .init(layers: 8, heads: 16, keyHeads: 16, window: 72, rotary: .init(base: 10000)))
        refinements = try (0..<2).map { try Refinement(weights, "decoder.upsample.\($0)") }
        expansion = try CausalConvolution(weights, "decoder.decoder.0")
        stages = try (1...4).map { try Stage(weights, "decoder.decoder.\($0)") }
        activation = try Snake(weights, "decoder.decoder.5")
        output = try CausalConvolution(weights, "decoder.decoder.6")
    }

    /// Samples for the frames of `codes`, shaped [frames, 16], from `start` on. The
    /// frames before it are context, so that the new speech continues them.
    package func decode(_ codes: MLXArray, from start: Int, checkpoint: () throws -> Void = {}) rethrows -> [Float] {
        let vectors = codebooks[codes + offsets]
        var x = matmul(vectors[0..., 0], projections[0])
        x = x + matmul(vectors[0..., 1...].sum(axis: 1), projections[1])
        x = transformerOutput(transformer(transformerInput(input(x.expandedDimensions(axis: 0)))))
        eval(x)

        var samples: [Float] = []
        samples.reserveCapacity((codes.dim(0) - start) * M5CodecEncoder.hop)
        let history = History()
        for position in stride(from: max(0, start - Self.context), to: codes.dim(0), by: Self.chunk) {
            try checkpoint()
            let end = min(codes.dim(0), position + Self.chunk)
            let wave = synthesize(x[0..., position..<end], history)
            eval([wave] + history.arrays)
            samples += wave.asArray(Float.self).dropFirst(max(0, start - position) * M5CodecEncoder.hop)
        }
        return samples
    }

    private func synthesize(_ x: MLXArray, _ history: History) -> MLXArray {
        history.rewind()
        var x = x
        for refinement in refinements { x = refinement(x, history) }
        x = expansion(x, history)
        for stage in stages { x = stage(x, history) }
        return clip(output(activation(x), history), min: -1, max: 1).asType(.float32)
    }
}
