package app

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestParseRecordOptions(t *testing.T) {
	opts, err := parseRecordOptions([]string{
		"-o", "voice.wav", "--duration", "3s", "--sample-rate", "24000", "--channels", "2", "--force",
	}, &bytes.Buffer{})
	if err != nil {
		t.Fatal(err)
	}
	if opts.output != "voice.wav" || opts.duration != 3*time.Second || opts.sampleRate != 24000 || opts.channels != 2 || !opts.force {
		t.Fatalf("unexpected options: %+v", opts)
	}
}

func TestValidateRecordOptions(t *testing.T) {
	valid := recordOptions{output: "voice.wav", duration: time.Second, sampleRate: 48000, channels: 1}
	if err := validateRecordOptions(valid, &bytes.Buffer{}); err != nil {
		t.Fatalf("valid options failed: %v", err)
	}

	tests := []recordOptions{
		{duration: time.Second, sampleRate: 48000, channels: 1},
		{output: "voice.mp3", duration: time.Second, sampleRate: 48000, channels: 1},
		{output: "voice.wav", duration: -1, sampleRate: 48000, channels: 1},
		{output: "voice.wav", duration: time.Second, sampleRate: 1000, channels: 1},
		{output: "voice.wav", duration: time.Second, sampleRate: 48000, channels: 3},
		{output: "voice.wav", sampleRate: 48000, channels: 1},
	}
	for _, opts := range tests {
		if err := validateRecordOptions(opts, &bytes.Buffer{}); err == nil {
			t.Fatalf("invalid options passed: %+v", opts)
		}
	}
}

func TestValidateRecordedWAV(t *testing.T) {
	name := filepath.Join(t.TempDir(), "test.wav")
	header := append([]byte("RIFF"), make([]byte, 4)...)
	header = append(header, []byte("WAVE")...)
	if err := os.WriteFile(name, header, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := validateRecordedWAV(name); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(name, []byte("not a wav file"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := validateRecordedWAV(name); err == nil {
		t.Fatal("invalid WAV passed validation")
	}
}
