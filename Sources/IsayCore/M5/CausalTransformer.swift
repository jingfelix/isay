import Foundation
import MLX

/// The causal transformer that all four M5 networks are built from.
///
/// They differ only in size and in a few choices, which the weight names reveal:
/// RMS or layer normalization, gated or plain feed-forward layers, and optional
/// learned scales on both residual branches.
struct CausalTransformer {
    struct Shape {
        var layers: Int
        var heads: Int
        /// Keys and values may be shared by groups of heads.
        var keyHeads: Int
        /// Every position sees this many positions, including itself; nil means all.
        var window: Int?
        var rotary: Rotary
    }

    /// Rotary position embedding over 64 dimensions per head.
    struct Rotary {
        static let dimensions = 64
        private let base: Float?
        private let periods: MLXArray?

        init(base: Float) {
            self.base = base
            periods = nil
        }

        /// Llama 3 rotation, whose slow components are slowed down further so that a
        /// model trained on `context` positions can be used beyond them.
        init(llamaBase base: Double, context: Double, factor: Double) {
            let values = stride(from: 0, to: Self.dimensions, by: 2).map { index -> Float in
                let period = pow(base, Double(index) / Double(Self.dimensions))
                let wavelength = 2 * Double.pi * period
                if wavelength < context / 4 { return Float(period) }
                if wavelength > context { return Float(period * factor) }
                let smooth = (context / wavelength - 1) / 3
                return Float(period / ((1 - smooth) / factor + smooth))
            }
            self.base = nil
            periods = MLXArray(values)
        }

        func callAsFunction(_ x: MLXArray, offset: Int) -> MLXArray {
            MLXFast.RoPE(
                x, dimensions: Self.dimensions, traditional: false, base: base, scale: 1, offset: offset,
                freqs: periods)
        }
    }

    /// Keys and values of the positions seen so far. Each layer has one array whose
    /// first heads are the keys and whose last heads are the values.
    struct Cache {
        fileprivate(set) var arrays: [MLXArray] = []
        var count: Int { arrays.first?.dim(2) ?? 0 }
    }

    private struct Norm {
        let weight: MLXArray
        let bias: MLXArray?

        init(_ weights: Weights, _ name: String) throws {
            weight = try weights(name + ".weight")
            bias = weights.has(name + ".bias") ? try weights(name + ".bias") : nil
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            guard let bias else { return MLXFast.rmsNorm(x, weight: weight, eps: 1e-5) }
            return MLXFast.layerNorm(x, weight: weight, bias: bias, eps: 1e-5)
        }
    }

    private struct Layer {
        let attentionNorm, feedForwardNorm: Norm
        /// Queries, keys and values for all heads.
        let input, output: Linear
        /// When gated, the first half of the expansion is the gate for the second.
        let expand, contract: Linear
        let isGated: Bool
        let attentionScale, feedForwardScale: MLXArray?

        init(_ weights: Weights, _ name: String) throws {
            attentionNorm = try Norm(weights, name + ".input_layernorm")
            feedForwardNorm = try Norm(weights, name + ".post_attention_layernorm")
            input = try Linear(weights, name + ".self_attn.qkv_proj")
            output = try Linear(weights, name + ".self_attn.o_proj")
            isGated = weights.has(name + ".mlp.gate_up_proj.weight")
            expand = try Linear(weights, name + (isGated ? ".mlp.gate_up_proj" : ".mlp.fc1"))
            contract = try Linear(weights, name + (isGated ? ".mlp.down_proj" : ".mlp.fc2"))
            let isScaled = weights.has(name + ".mlp_layer_scale.scale")
            attentionScale = isScaled ? try weights(name + ".self_attn_layer_scale.scale") : nil
            feedForwardScale = isScaled ? try weights(name + ".mlp_layer_scale.scale") : nil
        }

        func feedForward(_ x: MLXArray) -> MLXArray {
            let y = expand(x)
            guard isGated else { return contract(Kernels.gelu(y)) }
            let half = y.dim(-1) / 2
            return contract(CausalTransformer.gatedSiLU(y[.ellipsis, ..<half], y[.ellipsis, half...]))
        }
    }

    private static let gatedSiLU = compile(shapeless: true) { (gate: MLXArray, x: MLXArray) in
        gate * sigmoid(gate) * x
    }

    private let shape: Shape
    private let layers: [Layer]
    private let norm: Norm?

    init(_ weights: Weights, _ name: String, _ shape: Shape) throws {
        self.shape = shape
        layers = try (0..<shape.layers).map { try Layer(weights, "\(name).layers.\($0)") }
        norm = weights.has(name + ".norm.weight") ? try Norm(weights, name + ".norm") : nil
    }

    /// Continues the sequence in `cache` with `x`, shaped [1, time, channels].
    func callAsFunction(_ x: MLXArray, cache: inout Cache) -> MLXArray {
        let (time, past) = (x.dim(1), cache.count)
        let mask = mask(time: time, past: past)
        var x = x
        let (heads, keyHeads) = (shape.heads, shape.keyHeads)
        for (index, layer) in layers.enumerated() {
            let y = layer.input(layer.attentionNorm(x))
                .reshaped(1, time, heads + 2 * keyHeads, Rotary.dimensions).transposed(0, 2, 1, 3)
            let rotated = shape.rotary(y[0..., ..<(heads + keyHeads)], offset: past)
            var memory = concatenated([rotated[0..., heads...], y[0..., (heads + keyHeads)...]], axis: 1)
            if past > 0 {
                memory = concatenated([cache.arrays[index], memory], axis: 2)
                cache.arrays[index] = memory
            } else {
                cache.arrays.append(memory)
            }
            let attended = MLXFast.scaledDotProductAttention(
                queries: rotated[0..., ..<heads], keys: memory[0..., ..<keyHeads],
                values: memory[0..., keyHeads...], scale: 1 / Float(Rotary.dimensions).squareRoot(),
                mask: mask)
            let output = layer.output(attended.transposed(0, 2, 1, 3).reshaped(1, time, -1))
            x = x + (layer.attentionScale.map { output * $0 } ?? output)
            let change = layer.feedForward(layer.feedForwardNorm(x))
            x = x + (layer.feedForwardScale.map { change * $0 } ?? change)
        }
        return norm?(x) ?? x
    }

    /// Runs a whole sequence at once and lets go of each layer's buffers early.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var cache = Cache()
        return self(x, cache: &cache)
    }

    private func mask(time: Int, past: Int) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if time == 1, shape.window.map({ past < $0 }) ?? true { return .none }
        guard let window = shape.window, past + time > window else { return .causal }
        let positions = MLXArray(Int32(0)..<Int32(past + time))
        let distance = positions[past...].expandedDimensions(axis: 1) - positions
        return .array(distance .>= 0 .&& distance .< window)
    }
}
