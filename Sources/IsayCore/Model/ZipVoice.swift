import Foundation
import MLX
import MLXRandom

/// ZipVoice-Distill: text and a reference voice to acoustic features by flow matching.
package struct ZipVoice {
    static let featureDimension = 100
    private static let guidanceScale: Float = 3
    private static let timeShift: Float = 0.5

    private let embedding: MLXArray
    private let textEncoder: Zipformer
    private let decoder: Zipformer

    package init(_ weights: Weights) throws {
        embedding = try weights("embed.weight")
        textEncoder = try Zipformer(
            weights, "text_encoder", .init(downsampling: [1], layerCounts: [4], hasTime: false))
        decoder = try Zipformer(
            weights, "fm_decoder",
            .init(downsampling: [1, 2, 4, 2, 1], layerCounts: [2, 2, 4, 4, 4], hasTime: true))
    }

    /// Frames for the reference and the new speech together, assuming both are spoken at
    /// the same rate per token.
    package static func frameCount(promptFrames: Int, promptTokens: Int, tokens: Int, speed: Float) -> Int {
        let added = Float(promptFrames) / Float(max(promptTokens, 1)) * Float(max(tokens, 1)) / speed
        return promptFrames + Int(added.rounded(.up))
    }

    /// Encoded text stretched evenly over the frames, [frames, features].
    package func textCondition(tokens: [Int32], padding: Int32, frames: Int) throws -> MLXArray {
        let encoded = try textEncoder(
            embedding[MLXArray(tokens + [padding])], validCount: tokens.count,
            positions: PositionCache())
        // Frames left over by the integer division belong to the padding token.
        let framesPerToken = frames / tokens.count
        let indices = (0..<frames).map { frame in
            Int32(framesPerToken == 0 ? tokens.count : min(frame / framesPerToken, tokens.count))
        }
        return encoded[MLXArray(indices)]
    }

    /// Features for the new speech only, [frames, features].
    ///
    /// `promptFeatures` are the scaled features of the reference recording.
    func sample(
        tokens: [Int32], padding: Int32, promptTokenCount: Int, promptFeatures: MLXArray,
        steps: Int, speed: Float, checkpoint: () throws -> Void
    ) throws -> MLXArray {
        let promptFrames = promptFeatures.dim(0)
        let frames = Self.frameCount(
            promptFrames: promptFrames, promptTokens: promptTokenCount,
            tokens: tokens.count - promptTokenCount, speed: speed)
        let noise = MLXRandom.normal([1, frames, Self.featureDimension]).squeezed(axis: 0)
        let text = try textCondition(tokens: tokens, padding: padding, frames: frames)
        let features = try solve(
            noise: noise, text: text, promptFeatures: promptFeatures, steps: steps,
            checkpoint: checkpoint)
        return features[promptFrames...]
    }

    /// Integrate from noise to features with Euler steps. `checkpoint` runs before each
    /// step and may throw to stop early.
    package func solve(
        noise: MLXArray, text: MLXArray, promptFeatures: MLXArray, steps: Int,
        checkpoint: () throws -> Void = {}
    ) throws -> MLXArray {
        let frames = noise.dim(0)
        let speech = padded(
            promptFeatures.asType(.float16), widths: [.init((0, frames - promptFeatures.dim(0))), 0])
        let condition = concatenated([text.asType(.float16), speech], axis: 1)
        eval(condition)
        let positions = PositionCache()
        var x = noise
        for step in 0..<steps {
            try checkpoint()
            let time = Self.time(step, of: steps)
            let velocity = try self.velocity(x, condition: condition, time: time, positions: positions)
            x = x + velocity.asType(.float32) * (Self.time(step + 1, of: steps) - time)
            eval(x)
        }
        return x
    }

    package func velocity(
        _ x: MLXArray, condition: MLXArray, time: Float, positions: PositionCache,
        validCount: Int? = nil
    ) throws -> MLXArray {
        try decoder(
            concatenated([x.asType(.float16), condition], axis: 1), time: time,
            guidanceScale: Self.guidanceScale, validCount: validCount ?? x.dim(0), positions: positions)
    }

    /// Integration times, shifted toward the start where the flow changes fastest.
    private static func time(_ step: Int, of steps: Int) -> Float {
        let time = Float(step) / Float(steps)
        return timeShift * time / (1 + (timeShift - 1) * time)
    }
}
