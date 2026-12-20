import Foundation
import MLX

// ZipVoice's Zipformer, inference only and for a single utterance. Arrays are
// [time, channels]; the batch axis of the original implementation is dropped.

struct Linear {
    let weight: MLXArray
    let bias: MLXArray?

    init(_ weights: Weights, _ name: String) throws {
        weight = try weights(name + ".weight").transposed()
        bias = weights.has(name + ".bias") ? try weights(name + ".bias") : nil
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let x = x.asType(.float16)
        guard let bias else { return matmul(x, weight) }
        return addMM(bias, x, weight)
    }
}

/// Learned mix of a module's input and output, per channel.
struct Bypass {
    let scale: MLXArray

    init(_ weights: Weights, _ name: String) throws { scale = try weights(name + ".bypass_scale") }

    func callAsFunction(_ original: MLXArray, _ x: MLXArray) -> MLXArray {
        Self.mix(original, x, scale)
    }

    private static let mix = compile(shapeless: true) {
        (original: MLXArray, x: MLXArray, scale: MLXArray) in original + (x - original) * scale
    }
}

private struct FeedForward {
    let input: Linear
    let output: Linear

    init(_ weights: Weights, _ name: String) throws {
        input = try Linear(weights, name + ".in_proj")
        output = try Linear(weights, name + ".out_proj")
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { output(Kernels.swooshL(input(x))) }
}

private struct SelfAttention {
    let input: Linear
    let output: Linear

    init(_ weights: Weights, _ name: String) throws {
        input = try Linear(weights, name + ".in_proj")
        output = try Linear(weights, name + ".out_proj")
    }

    func callAsFunction(_ x: MLXArray, _ attention: MLXArray) -> MLXArray {
        let time = x.dim(0)
        let values = input(x).reshaped([time, attention.dim(0), -1]).transposed(1, 0, 2)
        return output(matmul(attention, values).transposed(1, 0, 2).reshaped([time, -1]))
    }
}

private struct NonlinearAttention {
    let input: Linear
    let output: Linear

    init(_ weights: Weights, _ name: String) throws {
        input = try Linear(weights, name + ".in_proj")
        output = try Linear(weights, name + ".out_proj")
    }

    /// Uses only the first attention head.
    func callAsFunction(_ x: MLXArray, _ attention: MLXArray) -> MLXArray {
        let parts = split(input(x), parts: 3, axis: -1)
        return output(matmul(attention[0], Kernels.tanhGate(parts[1], parts[0])) * parts[2])
    }
}

private struct Convolution {
    let input: Linear
    let output: Linear
    let kernel: MLXArray
    let bias: MLXArray

    init(_ weights: Weights, _ name: String) throws {
        input = try Linear(weights, name + ".in_proj")
        output = try Linear(weights, name + ".out_proj")
        kernel = try weights(name + ".depthwise_conv.weight")
        bias = try weights(name + ".depthwise_conv.bias")
    }

    func callAsFunction(_ x: MLXArray, validCount: Int) -> MLXArray {
        let parts = split(input(x), parts: 2, axis: -1)
        var x = Kernels.gatedLinearUnit(parts[0], parts[1])
        // Padding frames are zero, as are the frames beyond both ends. With explicit
        // padding MLX selects its dedicated depthwise kernel.
        let time = x.dim(0)
        let margin = kernel.dim(1) / 2
        if validCount < time { x = x[0..<validCount] }
        x = padded(x, widths: [.init((margin, margin + time - validCount)), 0])
        x = conv1d(x.expandedDimensions(axis: 0), kernel, groups: kernel.dim(0)).squeezed(axis: 0)
        return output(Kernels.swooshR(x + bias))
    }
}

private struct EncoderLayer {
    let attentionInput: Linear
    let attentionPosition: Linear
    let feedForward: [FeedForward]
    let nonlinearAttention: NonlinearAttention
    let selfAttention: [SelfAttention]
    let convolution: [Convolution]
    let normBias: MLXArray
    let normScale: MLXArray
    let bypass: Bypass
    let bypassMiddle: Bypass

    init(_ weights: Weights, _ name: String) throws {
        attentionInput = try Linear(weights, name + ".self_attn_weights.in_proj")
        attentionPosition = try Linear(weights, name + ".self_attn_weights.linear_pos")
        feedForward = try (1...3).map { try FeedForward(weights, name + ".feed_forward\($0)") }
        nonlinearAttention = try NonlinearAttention(weights, name + ".nonlin_attention")
        selfAttention = try (1...2).map { try SelfAttention(weights, name + ".self_attn\($0)") }
        convolution = try (1...2).map { try Convolution(weights, name + ".conv_module\($0)") }
        normBias = try weights(name + ".norm.bias")
        normScale = exp(try weights(name + ".norm.log_scale").asType(.float32))
        eval(normScale)
        bypass = try Bypass(weights, name + ".bypass")
        bypassMiddle = try Bypass(weights, name + ".bypass_mid")
        guard attentionInput.weight.dim(1) == Kernels.attentionProjection else {
            throw IsayError("\(name) has an unexpected attention size")
        }
    }

    func callAsFunction(
        _ original: MLXArray, positions: MLXArray, time: MLXArray?, validCount: Int
    ) throws -> MLXArray {
        let attention = try Kernels.attentionWeights(
            projection: attentionInput(original), positions: attentionPosition(positions),
            validCount: validCount)
        var x = original
        if let time { x = x + time }
        x = x + feedForward[0](x)
        x = x + nonlinearAttention(x, attention)
        x = x + selfAttention[0](x, attention)
        if let time { x = x + time }
        x = x + convolution[0](x, validCount: validCount)
        x = x + feedForward[1](x)
        x = bypassMiddle(original, x)
        x = x + selfAttention[1](x, attention)
        if let time { x = x + time }
        x = x + convolution[1](x, validCount: validCount)
        x = x + feedForward[2](x)
        return bypass(original, Kernels.biasNorm(x, bias: normBias, scale: normScale))
    }
}

/// A stack of layers at one time resolution.
private struct Encoder {
    private struct Resampling {
        let factor: Int
        let weights: MLXArray
        let combine: Bypass
    }

    private let layers: [EncoderLayer]
    private let timeProjection: Linear?
    private let resampling: Resampling?

    init(_ weights: Weights, _ name: String, layerCount: Int, factor: Int, hasTime: Bool) throws {
        var inner = name
        if factor > 1 {
            inner += ".encoder"
            let bias = try weights(name + ".downsample.bias").asType(.float32)
            let mix = softmax(bias, axis: 0, precise: true).asType(.float16).reshaped([1, factor, 1])
            eval(mix)
            resampling = Resampling(
                factor: factor, weights: mix, combine: try Bypass(weights, name + ".out_combiner"))
        } else {
            resampling = nil
        }
        layers = try (0..<layerCount).map { try EncoderLayer(weights, inner + ".layers.\($0)") }
        timeProjection = hasTime ? try Linear(weights, inner + ".time_emb.1") : nil
    }

    func callAsFunction(
        _ original: MLXArray, time: MLXArray?, validCount: Int, positions: PositionCache
    ) throws -> MLXArray {
        var x = resampling.map { downsample(original, $0) } ?? original
        let time = timeProjection.flatMap { projection in time.map { projection(Kernels.swooshR($0)) } }
        let factor = resampling?.factor ?? 1
        let validCount = (validCount + factor - 1) / factor
        for layer in layers {
            x = try layer(x, positions: positions(x.dim(0)), time: time, validCount: validCount)
            // Start on this layer while the CPU prepares the next one. MLX pauses the
            // CPU when the buffers in flight exceed the limit set by `Engine`.
            asyncEval(x)
        }
        guard let resampling else { return x }
        let (length, channels) = (x.dim(0), x.dim(1))
        x = broadcast(x.expandedDimensions(axis: 1), to: [length, resampling.factor, channels])
            .reshaped([length * resampling.factor, channels])
        return resampling.combine(original, x[0..<original.dim(0)])
    }

    /// Weighted average of each group of frames; the last frame fills an incomplete group.
    private func downsample(_ x: MLXArray, _ resampling: Resampling) -> MLXArray {
        let (time, channels) = (x.dim(0), x.dim(1))
        let length = (time + resampling.factor - 1) / resampling.factor
        let missing = length * resampling.factor - time
        var x = x
        if missing > 0 {
            x = concatenated([x, broadcast(x[(time - 1)..<time], to: [missing, channels])], axis: 0)
        }
        return (x.reshaped([length, resampling.factor, channels]) * resampling.weights).sum(axis: 1)
    }
}

/// Relative position encodings by sequence length, shared by the layers of one utterance.
package final class PositionCache {
    private static let dimension = 48
    private var encodings: [Int: MLXArray] = [:]

    package init() {}

    /// [2 * time - 1, 48], from the most distant past frame to the most distant future one.
    func callAsFunction(_ time: Int) -> MLXArray {
        if let encoding = encodings[time] { return encoding }
        let dimension = Float(Self.dimension)
        let compression = dimension.squareRoot()
        let scale = dimension / (2 * Float.pi)
        var values = [Float16](repeating: 0, count: (2 * time - 1) * Self.dimension)
        for row in 0..<(2 * time - 1) {
            let position = Float(row - (time - 1))
            let sign: Float = position == 0 ? 0 : (position < 0 ? -1 : 1)
            let compressed = compression * sign * (log(abs(position) + compression) - log(compression))
            let angle = atan(compressed / scale)
            for index in 0..<(Self.dimension / 2) {
                let phase = angle * Float(index + 1)
                values[row * Self.dimension + 2 * index] = Float16(cos(phase))
                values[row * Self.dimension + 2 * index + 1] = Float16(sin(phase))
            }
            values[(row + 1) * Self.dimension - 1] = 1
        }
        let encoding = MLXArray(values, [2 * time - 1, Self.dimension])
        encodings[time] = encoding
        return encoding
    }
}

struct Zipformer {
    struct Configuration {
        var downsampling: [Int]
        var layerCounts: [Int]
        var hasTime: Bool
    }

    private static let timeDimension = 192

    private let input: Linear
    private let output: Linear
    private let encoders: [Encoder]
    private let timeLayers: (Linear, Linear)?
    private let guidance: Linear?

    init(_ weights: Weights, _ name: String, _ configuration: Configuration) throws {
        input = try Linear(weights, name + ".in_proj")
        output = try Linear(weights, name + ".out_proj")
        encoders = try configuration.downsampling.indices.map { index in
            try Encoder(
                weights, "\(name).encoders.\(index)", layerCount: configuration.layerCounts[index],
                factor: configuration.downsampling[index], hasTime: configuration.hasTime)
        }
        if configuration.hasTime {
            timeLayers = (
                try Linear(weights, name + ".time_embed.0"), try Linear(weights, name + ".time_embed.2")
            )
            guidance = try Linear(weights, name + ".guidance_scale_embed")
        } else {
            timeLayers = nil
            guidance = nil
        }
    }

    /// `time` and `guidanceScale` condition the flow-matching decoder.
    func callAsFunction(
        _ x: MLXArray, time: Float? = nil, guidanceScale: Float = 0, validCount: Int,
        positions: PositionCache
    ) throws -> MLXArray {
        var embedding: MLXArray?
        if let time, let timeLayers, let guidance {
            let sum =
                Self.sinusoid(time) + guidance(Self.sinusoid(guidanceScale)).asType(.float32)
            embedding = timeLayers.1(Kernels.swooshR(timeLayers.0(sum)))
        }
        var x = input(x)
        for encoder in encoders {
            x = try encoder(x, time: embedding, validCount: validCount, positions: positions)
        }
        return output(x)
    }

    private static func sinusoid(_ value: Float) -> MLXArray {
        let half = timeDimension / 2
        let angles = (0..<half).map { value * exp(-log(Float(10000)) * Float($0) / Float(half)) }
        return MLXArray(angles.map { cos($0) } + angles.map { sin($0) })
    }
}
