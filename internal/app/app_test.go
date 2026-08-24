package app

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRunHelpAndVersion(t *testing.T) {
	for _, test := range []struct {
		args []string
		want string
	}{
		{args: []string{"help"}, want: "isay clones a voice"},
		{args: []string{"version"}, want: "isay test-version"},
	} {
		var stdout, stderr bytes.Buffer
		if code := Run(context.Background(), test.args, &stdout, &stderr, "test-version"); code != 0 {
			t.Fatalf("Run(%v) returned %d: %s", test.args, code, stderr.String())
		}
		if !strings.Contains(stdout.String(), test.want) {
			t.Fatalf("Run(%v) output %q, want substring %q", test.args, stdout.String(), test.want)
		}
	}
}

func TestParseSynthOptions(t *testing.T) {
	opts, err := parseSynthOptions([]string{
		"-r", "voice.wav",
		"--reference-text", "reference",
		"-o", "result.wav",
		"hello", "world",
	}, &bytes.Buffer{})
	if err != nil {
		t.Fatal(err)
	}
	if opts.reference != "voice.wav" || opts.referenceText != "reference" || opts.output != "result.wav" || opts.text != "hello world" {
		t.Fatalf("unexpected options: %+v", opts)
	}
	if !opts.outputSet {
		t.Fatal("explicit -o was not detected")
	}
}

func TestParsePlayWithoutPersistentOutput(t *testing.T) {
	opts, err := parseSynthOptions([]string{
		"-r", "voice.wav", "--reference-text", "reference", "-p", "hello",
	}, &bytes.Buffer{})
	if err != nil {
		t.Fatal(err)
	}
	if !opts.play || opts.output != "" || opts.outputSet {
		t.Fatalf("unexpected playback options: %+v", opts)
	}
}

func TestPrepareTemporaryOutput(t *testing.T) {
	path, temporary, err := prepareOutput(synthOptions{play: true})
	if err != nil {
		t.Fatal(err)
	}
	defer os.Remove(path)
	if !temporary || filepath.Ext(path) != ".wav" {
		t.Fatalf("prepareOutput() = %q, %v", path, temporary)
	}
}

func TestValidateSynthOptions(t *testing.T) {
	reference := filepath.Join(t.TempDir(), "reference.wav")
	if err := os.WriteFile(reference, []byte("not actually decoded during validation"), 0o644); err != nil {
		t.Fatal(err)
	}
	valid := synthOptions{
		reference: reference, referenceText: "transcript", text: "hello", output: "out.wav", outputSet: true,
		provider: "auto", threads: 2, steps: 4, speed: 1, minChars: 10, socket: filepath.Join(t.TempDir(), "isay.sock"),
	}
	if err := validateSynthOptions(valid); err != nil {
		t.Fatalf("valid options failed: %v", err)
	}

	invalid := valid
	invalid.provider = "metal"
	if err := validateSynthOptions(invalid); err == nil || !strings.Contains(err.Error(), "unsupported provider") {
		t.Fatalf("unexpected provider validation result: %v", err)
	}
}
