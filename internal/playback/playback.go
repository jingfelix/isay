package playback

import (
	"context"
	"fmt"
	"os/exec"
	"runtime"
)

const macOSPlayer = "/usr/bin/afplay"

// Supported reports whether isay has a system audio player for this platform.
func Supported() bool {
	return runtime.GOOS == "darwin"
}

// Play blocks until the generated WAV has finished playing or ctx is canceled.
func Play(ctx context.Context, filename string) error {
	if !Supported() {
		return fmt.Errorf("speaker playback is currently supported only on macOS")
	}
	if _, err := exec.LookPath(macOSPlayer); err != nil {
		return fmt.Errorf("find macOS audio player: %w", err)
	}
	if err := exec.CommandContext(ctx, macOSPlayer, filename).Run(); err != nil {
		return fmt.Errorf("play audio: %w", err)
	}
	return nil
}
