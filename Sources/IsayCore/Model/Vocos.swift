import Accelerate
import Foundation
import MLX

/// The 24 kHz Vocos vocoder: ConvNeXt blocks on the GPU, inverse STFT on the CPU.
package struct Vocos {
    private struct Norm {
        let weight: MLXArray
        let bias: MLXArray

        init(_ weights: Weights, _ name: String) throws {
            weight = try weights(name + ".weight")
            bias = try weights(name + ".bias")
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            MLXFast.layerNorm(x, weight: weight, bias: bias, eps: 1e-6)
        }
    }

    private struct Block {
        let kernel: MLXArray
        let kernelBias: MLXArray
        let norm: Norm
        let expand: Linear
        let contract: Linear
        let scale: MLXArray

        init(_ weights: Weights, _ name: String) throws {
            kernel = try weights(name + ".dwconv.weight")
            kernelBias = try weights(name + ".dwconv.bias")
            norm = try Norm(weights, name + ".norm")
            expand = try Linear(weights, name + ".pwconv1")
            contract = try Linear(weights, name + ".pwconv2")
            scale = try weights(name + ".gamma")
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let y = Vocos.convolve(x, kernel, kernelBias, groups: kernel.dim(0))
            return x + contract(Kernels.gelu(expand(norm(y)))) * scale
        }
    }

    private let kernel: MLXArray
    private let kernelBias: MLXArray
    private let inputNorm: Norm
    private let blocks: [Block]
    private let outputNorm: Norm
    private let head: Linear

    package init(_ weights: Weights) throws {
        kernel = try weights("backbone.embed.weight")
        kernelBias = try weights("backbone.embed.bias")
        inputNorm = try Norm(weights, "backbone.norm")
        blocks = try (0..<8).map { try Block(weights, "backbone.convnext.\($0)") }
        outputNorm = try Norm(weights, "backbone.final_layer_norm")
        head = try Linear(weights, "head.out")
    }

    private static func convolve(
        _ x: MLXArray, _ kernel: MLXArray, _ bias: MLXArray, groups: Int
    ) -> MLXArray {
        let margin = kernel.dim(1) / 2
        let x = padded(x, widths: [.init((margin, margin)), 0]).expandedDimensions(axis: 0)
        return conv1d(x, kernel, groups: groups).squeezed(axis: 0) + bias
    }

    /// Log-mel features [frames, 100] to samples.
    ///
    /// `checkpoint` runs after the GPU work and may stop before its result is read.
    package func decode(_ features: MLXArray, checkpoint: () throws -> Void = {}) rethrows -> [Float] {
        var x = inputNorm(Self.convolve(features.asType(.float16), kernel, kernelBias, groups: 1))
        for block in blocks {
            x = block(x)
            asyncEval(x)
        }
        let spectrum = head(outputNorm(x))
        eval(spectrum)
        try checkpoint()
        return InverseSTFT.shared.samples(
            spectrum: spectrum.asArray(Float16.self), frames: features.dim(0))
    }
}

/// Overlap-add synthesis with a periodic Hann window of 1024 samples and a hop of 256.
final class InverseSTFT {
    static let shared = InverseSTFT()

    private static let size = 1024
    private static let hop = 256
    private static let bins = size / 2 + 1

    private let transform = vDSP.FFT(log2n: 10, radix: .radix2, ofType: DSPSplitComplex.self)!
    private let window = (0..<size).map { 0.5 - 0.5 * cos(2 * Float.pi * Float($0) / Float(size)) }

    /// `spectrum` holds log magnitudes and then phases for every frame.
    func samples(spectrum: [Float16], frames: Int) -> [Float] {
        let (size, hop, bins) = (Self.size, Self.hop, Self.bins)
        var signal = [Float](repeating: 0, count: (frames - 1) * hop + size)
        var envelope = signal
        let squaredWindow = vDSP.square(window)
        var real = [Float](repeating: 0, count: size / 2)
        var imaginary = real
        var frameSamples = [Float](repeating: 0, count: size)

        for frame in 0..<frames {
            let values = spectrum[(frame * 2 * bins)..<((frame + 1) * 2 * bins)].map { Float($0) }
            let magnitudes = vForce.exp(values[..<bins]).map { min($0, 100) }
            let phases = Array(values[bins...])
            let cosines = vForce.cos(phases)
            let sines = vForce.sin(phases)
            for bin in 1..<(size / 2) {
                real[bin] = magnitudes[bin] * cosines[bin]
                imaginary[bin] = magnitudes[bin] * sines[bin]
            }
            // vDSP packs the two purely real bins together.
            real[0] = magnitudes[0] * cosines[0]
            imaginary[0] = magnitudes[bins - 1] * cosines[bins - 1]

            real.withUnsafeMutableBufferPointer { real in
                imaginary.withUnsafeMutableBufferPointer { imaginary in
                    var split = DSPSplitComplex(
                        realp: real.baseAddress!, imagp: imaginary.baseAddress!)
                    withUnsafePointer(to: split) { transform.inverse(input: $0.pointee, output: &split) }
                    frameSamples.withUnsafeMutableBytes {
                        vDSP_ztoc(
                            &split, 1, $0.bindMemory(to: DSPComplex.self).baseAddress!, 2,
                            vDSP_Length(size / 2))
                    }
                }
            }
            let start = frame * hop
            for index in 0..<size {
                signal[start + index] += frameSamples[index] * window[index] / Float(size)
                envelope[start + index] += squaredWindow[index]
            }
        }
        let range = (size / 2)..<(signal.count - size / 2)
        return vDSP.divide(signal[range], envelope[range])
    }
}
