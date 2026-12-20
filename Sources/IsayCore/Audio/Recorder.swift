import AVFoundation
import Foundation

/// Records the default microphone to a 16-bit PCM WAV file.
final class Recorder {
    private let recorder: AVAudioRecorder

    init(url: URL, sampleRate: Int, channels: Int) throws {
        try Self.requestPermission()
        recorder = try AVAudioRecorder(
            url: url,
            settings: [
                AVFormatIDKey: Int(kAudioFormatLinearPCM),
                AVAudioFileTypeKey: Int(kAudioFileWAVEType),
                AVSampleRateKey: Double(sampleRate),
                AVNumberOfChannelsKey: channels,
                AVLinearPCMBitDepthKey: 16,
                AVLinearPCMIsBigEndianKey: false,
                AVLinearPCMIsFloatKey: false,
            ])
        guard recorder.prepareToRecord(), recorder.record() else {
            throw IsayError("the default audio input could not start recording")
        }
    }

    /// Finishes the file.
    func stop() { recorder.stop() }

    private static func requestPermission() throws {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: return
        case .notDetermined:
            let answered = DispatchSemaphore(value: 0)
            var isGranted = false
            AVCaptureDevice.requestAccess(for: .audio) {
                isGranted = $0
                answered.signal()
            }
            answered.wait()
            guard isGranted else { throw IsayError("microphone permission was denied") }
        default:
            throw IsayError(
                "microphone access is denied; enable it in System Settings > Privacy & Security > Microphone")
        }
    }
}

/// Plays a finished file through the default speaker.
enum Player {
    static func play(_ url: URL, cancellation: Cancellation) throws {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/afplay")
        process.arguments = [url.path]
        try process.run()
        while process.isRunning {
            if cancellation.wait(timeout: 0.05) == .cancelled {
                process.terminate()
                process.waitUntilExit()
                throw CancellationError()
            }
        }
        guard process.terminationStatus == 0 else {
            throw IsayError("afplay failed with status \(process.terminationStatus)")
        }
    }
}
