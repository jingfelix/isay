import Foundation
import MLX
import MLXRandom

/// The M5 language model: text and reference codes in, new speech codes out.
///
/// Speech is 12.5 frames per second of 16 codes each. The backbone reads all frames
/// so far; a smaller decoder then picks the 16 codes of the next frame one by one.
/// Code 0 means "end", so the codec's own codes are shifted by one.
package final class M5Language {
    package static let codebooks = 16
    static let channels = 512
    private static let vocabulary = 2051
    /// The model may not end before it has produced this many frames.
    private static let minimumFrames = 7
    private static let temperature: Float = 0.9
    private static let candidates = 10

    private let backbone: CausalTransformer
    private let decoder: CausalTransformer
    private let codeEmbeddings: MLXArray
    private let projection: Linear
    private let firstHead: Linear
    private let heads: MLXArray
    private let offsets = MLXArray((0..<Int32(codebooks)).map { $0 * Int32(vocabulary) })
    /// Backbone output, random key and the lowest allowed first code, to the codes of one
    /// frame and its embedding. Its shapes never change, so it is traced only once.
    private var decodeFrame: (([MLXArray]) -> [MLXArray])!

    package init(_ weights: Weights) throws {
        let rotary = CausalTransformer.Rotary(llamaBase: 500_000, context: 2048, factor: 32)
        func shape(_ layers: Int) -> CausalTransformer.Shape {
            .init(layers: layers, heads: 8, keyHeads: 2, window: nil, rotary: rotary)
        }
        backbone = try CausalTransformer(weights, "backbone", shape(8))
        decoder = try CausalTransformer(weights, "decoder", shape(5))
        codeEmbeddings = try weights("audio_embeddings.weight")
        projection = try Linear(weights, "projection")
        firstHead = try Linear(weights, "codebook0_head")
        heads = try weights("audio_head")
        eval(offsets)
        decodeFrame = compile { [unowned self] in
            let (codes, embedding, _) = self.decode(
                $0[0], choose: Self.sampler(key: $0[1], lowestFirstCode: $0[2]))
            return [codes, embedding]
        }
    }

    /// Sum of the embeddings of all codes in each frame: [frames, 16] to [frames, 512].
    package func embed(_ codes: MLXArray) -> MLXArray {
        codeEmbeddings[codes + offsets].sum(axis: 1)
    }

    /// Speech codes that continue `prefix`, shaped [time, 512], without the end frame.
    /// `isComplete` is false when the model did not end within `maximumFrames`.
    func generate(
        prefix: MLXArray, maximumFrames: Int, key: MLXArray, checkpoint: () throws -> Void
    ) throws -> (codes: [Int32], isComplete: Bool) {
        var cache = CausalTransformer.Cache()
        var hidden = backbone(prefix.expandedDimensions(axis: 0), cache: &cache)[0..., (-1)...]
        eval([hidden] + cache.arrays)
        let keys = MLXRandom.split(key: key, into: maximumFrames)
        let (mayEnd, mayNotEnd) = (MLXArray(Int32(0)), MLXArray(Int32(1)))

        var codes: [Int32] = []
        var pending: MLXArray?
        /// Reads the newest frame; false at the end of the speech.
        func collect(_ frame: MLXArray) -> Bool {
            let values = frame.asArray(Int32.self)
            guard values.contains(where: { $0 != 0 }) else { return false }
            codes += values.map { max(0, $0 - 1) }
            return true
        }
        for index in 0..<maximumFrames {
            let results = decodeFrame([
                hidden, keys[index], index < Self.minimumFrames ? mayNotEnd : mayEnd,
            ])
            hidden = backbone(results[1], cache: &cache)
            // The GPU works on this frame while the CPU reads the one before it.
            asyncEval([results[0], hidden] + cache.arrays)
            if let pending, !collect(pending) { return (codes, true) }
            pending = results[0]
            try checkpoint()
        }
        if let pending, !collect(pending) { return (codes, true) }
        return (codes, false)
    }

    /// Scores of all codes when every frame is replaced by the one in `codes`, shaped
    /// [frames, 16] and counted from 1. Used to compare with the original.
    package func scores(prefix: MLXArray, codes: MLXArray) -> MLXArray {
        var cache = CausalTransformer.Cache()
        var hidden = backbone(prefix.expandedDimensions(axis: 0), cache: &cache)[0..., (-1)...]
        return stacked(
            (0..<codes.dim(0)).map { frame in
                let (_, embedding, scores) = decode(hidden) { codes[frame, $1] }
                hidden = backbone(embedding, cache: &cache)
                eval([scores, hidden] + cache.arrays)
                return scores
            })
    }

    /// Picks the codes of one frame with `choose(scores, codebook)`.
    private func decode(
        _ hidden: MLXArray, choose: (MLXArray, Int) -> MLXArray
    ) -> (codes: MLXArray, embedding: MLXArray, scores: MLXArray) {
        let scores = firstHead(hidden).reshaped(Self.vocabulary)
        var (codes, allScores) = ([choose(scores, 0)], [scores])
        func embedding(_ codebook: Int) -> MLXArray {
            codeEmbeddings[codes[codebook] + codebook * Self.vocabulary].reshaped(1, 1, Self.channels)
        }
        var total = embedding(0)
        var input = concatenated([hidden, total], axis: 1)
        var cache = CausalTransformer.Cache()
        for codebook in 1..<Self.codebooks {
            let output = decoder(projection(input), cache: &cache)[0, (-1)...]
            let scores = matmul(output, heads[codebook - 1]).reshaped(Self.vocabulary)
            codes.append(choose(scores, codebook))
            allScores.append(scores)
            input = embedding(codebook)
            total = total + input
        }
        return (stacked(codes).asType(.int32), total, stacked(allScores))
    }

    /// Samples among the ten most likely codes: adding Gumbel noise to the scores and
    /// taking the best is the same as drawing from their softmax distribution.
    private static func sampler(
        key: MLXArray, lowestFirstCode: MLXArray
    ) -> (MLXArray, Int) -> MLXArray {
        let noise = MLXRandom.gumbel([codebooks, candidates], key: key)
        return { scores, codebook in
            samplingKernel(
                [scores, noise[codebook], codebook == 0 ? lowestFirstCode : MLXArray(Int32(0))],
                grid: (1, 1, 1), threadGroup: (1, 1, 1),
                outputShapes: [[]], outputDTypes: [.int32])[0]
        }
    }

    private static let samplingKernel = MLXFast.metalKernel(
        name: "isay_sample", inputNames: ["scores", "noise", "lowest"], outputNames: ["out"],
        source: """
            constexpr int K = \(candidates);
            float best[K];
            int codes[K];
            for (int i = 0; i < K; i++) { best[i] = -INFINITY; codes[i] = 0; }
            for (int code = lowest; code < \(vocabulary); code++) {
                float score = scores[code];
                if (score <= best[K - 1]) continue;
                int i = K - 1;
                for (; i > 0 && best[i - 1] < score; i--) {
                    best[i] = best[i - 1];
                    codes[i] = codes[i - 1];
                }
                best[i] = score;
                codes[i] = code;
            }
            int chosen = 0;
            float highest = -INFINITY;
            for (int i = 0; i < K; i++) {
                float score = best[i] / \(temperature)f + noise[i];
                if (score > highest) { highest = score; chosen = codes[i]; }
            }
            out[0] = chosen;
            """)
}
