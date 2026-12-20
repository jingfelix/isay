import Foundation
import MLX

/// Metal kernels that replace chains of MLX operations.
///
/// Intermediate values live in GPU registers instead of full-size buffers, which
/// saves memory and also lets the arithmetic run in 32-bit floats at no cost.
enum Kernels {
    /// log(1 + exp(x - 4)) - 0.08x - 0.035
    static let swooshL = compile(shapeless: true) { (x: MLXArray) in
        swoosh(x, shift: 4, offset: 0.035)
    }

    /// log(1 + exp(x - 1)) - 0.08x - 0.313261687
    static let swooshR = compile(shapeless: true) { (x: MLXArray) in
        swoosh(x, shift: 1, offset: 0.313261687)
    }

    private static func swoosh(_ x: MLXArray, shift: Float, offset: Float) -> MLXArray {
        let x = x.asType(.float32)
        return (logAddExp(MLXArray(Float(0)), x - shift) - 0.08 * x - offset).asType(.float16)
    }

    static let gatedLinearUnit = compile(shapeless: true) { (x: MLXArray, gate: MLXArray) in
        x * sigmoid(gate)
    }

    static let tanhGate = compile(shapeless: true) { (x: MLXArray, gate: MLXArray) in
        x * tanh(gate)
    }

    /// Exact GELU, followed by nothing: the caller applies the next projection.
    static let gelu = compile(shapeless: true) { (x: MLXArray) in
        let x = x.asType(.float32)
        return (x * (1 + erf(x * Float(0.5).squareRoot())) / 2).asType(.float16)
    }

    // MARK: BiasNorm

    /// x * exp(logScale) / rms(x - bias) over the last axis of a [time, channels] array.
    static func biasNorm(_ x: MLXArray, bias: MLXArray, scale: MLXArray) -> MLXArray {
        biasNormKernel(
            [x, bias, scale], grid: (x.dim(0), 1, 1), threadGroup: (min(x.dim(0), 64), 1, 1),
            outputShapes: [x.shape], outputDTypes: [.float16])[0]
    }

    private static let biasNormKernel = MLXFast.metalKernel(
        name: "isay_bias_norm", inputNames: ["x", "bias", "scale"], outputNames: ["out"],
        source: """
            uint channels = x_shape[1];
            uint row = thread_position_in_grid.x * channels;
            float sum = 0;
            for (uint c = 0; c < channels; c++) {
                float d = float(x[row + c]) - float(bias[c]);
                sum += d * d;
            }
            float factor = scale * rsqrt(sum / channels);
            for (uint c = 0; c < channels; c++) {
                out[row + c] = half(float(x[row + c]) * factor);
            }
            """)

    // MARK: Attention weights

    static let heads = 4
    static let queryDim = 32
    static let positionDim = 4
    /// Values per frame in the attention projection: query, key and position query.
    static let attentionProjection = heads * (2 * queryDim + positionDim)

    /// Attention probabilities [heads, time, time] with relative positions.
    ///
    /// Computing a whole row in threadgroup memory avoids four further buffers of
    /// this size: content scores, position scores, their sum and the masked sum.
    /// Keys from `validCount` on are padding.
    static func attentionWeights(
        projection: MLXArray, positions: MLXArray, validCount: Int
    ) throws -> MLXArray {
        let time = projection.dim(0)
        guard let (_, kernel) = attentionKernels.first(where: { time <= $0.maximumTime }) else {
            throw IsayError(
                "a sentence is too long to synthesize at once; add punctuation or shorten the text")
        }
        return kernel(
            [projection, positions, MLXArray(Int32(validCount))],
            grid: (attentionThreads, time, heads), threadGroup: (attentionThreads, 1, 1),
            outputShapes: [[heads, time, time]], outputDTypes: [.float16])[0]
    }

    /// Longest reference plus generated speech in one chunk, in model frames.
    static let maximumTime = 7680
    private static let attentionThreads = 128

    // Threadgroup memory has a fixed size per kernel; small rows let the GPU run
    // more threadgroups at once.
    private static let attentionKernels: [(maximumTime: Int, kernel: MLXFast.MLXFastKernel)] =
        [1024, 2048, 4096, maximumTime].map { maximumTime in
            (maximumTime, makeAttentionKernel(maximumTime: maximumTime))
        }

    private static func makeAttentionKernel(maximumTime: Int) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "isay_attention_\(maximumTime)", inputNames: ["x", "pos", "valid"],
            outputNames: ["out"],
            source: """
                constexpr uint Q = \(queryDim / 4), STRIDE = \(attentionProjection / 4);
                constexpr uint KEYS = \(heads * queryDim / 4), POSITIONS = \(2 * heads * queryDim / 4);
                threadgroup float scores[\(maximumTime)];
                threadgroup float partial[64];
                uint time = x_shape[0];
                uint row = threadgroup_position_in_grid.y, head = threadgroup_position_in_grid.z;
                uint count = threads_per_threadgroup.x, lane = thread_position_in_threadgroup.x;
                uint group = simdgroup_index_in_threadgroup, groups = simdgroups_per_threadgroup;

                const device half4* frames = (const device half4*)x;
                const device half4* offsets = (const device half4*)pos;
                half4 query[Q];
                for (uint d = 0; d < Q; d++) query[d] = frames[row * STRIDE + head * Q + d];
                half4 position = frames[row * STRIDE + POSITIONS + head];

                float largest = -INFINITY;
                for (uint j = lane; j < time; j += count) {
                    const device half4* key = frames + j * STRIDE + KEYS + head * Q;
                    float score = 0;
                    for (uint d = 0; d < Q; d++) score += dot(float4(query[d]), float4(key[d]));
                    score += dot(float4(position), float4(offsets[(time - 1 - row + j) * \(heads) + head]));
                    if (int(j) >= valid) score = -1000.0f;
                    scores[j] = score;
                    largest = max(largest, score);
                }
                partial[group] = simd_max(largest);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint g = 0; g < groups; g++) largest = max(largest, partial[g]);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float sum = 0;
                for (uint j = lane; j < time; j += count) {
                    scores[j] = exp(scores[j] - largest);
                    sum += scores[j];
                }
                partial[group] = simd_sum(sum);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                sum = 0;
                for (uint g = 0; g < groups; g++) sum += partial[g];

                size_t base = (size_t(head) * time + row) * time;
                for (uint j = lane; j < time; j += count) out[base + j] = half(scores[j] / sum);
                """)
    }
}
