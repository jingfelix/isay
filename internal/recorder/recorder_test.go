package recorder

import "testing"

func TestStartRejectsInvalidOptions(t *testing.T) {
	tests := []struct {
		path       string
		sampleRate int
		channels   int
	}{
		{"", 48000, 1},
		{"recording.wav", 7999, 1},
		{"recording.wav", 48000, 0},
		{"recording.wav", 48000, 3},
	}
	for _, test := range tests {
		if _, err := Start(test.path, test.sampleRate, test.channels); err == nil {
			t.Fatalf("Start(%q, %d, %d) succeeded", test.path, test.sampleRate, test.channels)
		}
	}
}
