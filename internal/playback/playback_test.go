package playback

import (
	"os"
	"runtime"
	"testing"
)

func TestSupportedAndPlayerAvailability(t *testing.T) {
	want := runtime.GOOS == "darwin"
	if got := Supported(); got != want {
		t.Fatalf("Supported() = %v, want %v", got, want)
	}
	if want {
		if info, err := os.Stat(macOSPlayer); err != nil || !info.Mode().IsRegular() {
			t.Fatalf("macOS player is unavailable: info=%v err=%v", info, err)
		}
	}
}
