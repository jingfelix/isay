package app

import (
	"bytes"
	"context"
	"io"
	"os"
	"path/filepath"
	"testing"
	"time"
)

type fakeGenerator struct {
	request chan generationRequest
}

func (f *fakeGenerator) Generate(_ context.Context, req generationRequest, _ io.Writer) (generationResult, error) {
	f.request <- req
	if err := os.WriteFile(req.Output, []byte("fake wav"), 0o644); err != nil {
		return generationResult{}, err
	}
	return generationResult{
		Provider:        "test",
		SampleRate:      24000,
		NumSamples:      24000,
		DurationSeconds: 1,
		ElapsedMillis:   100,
		RTF:             0.1,
	}, nil
}

func TestDaemonRoundTrip(t *testing.T) {
	dir := t.TempDir()
	socketPath := filepath.Join(dir, "isay.sock")
	outputPath := filepath.Join(dir, "output.wav")
	ctx, cancel := context.WithCancel(context.Background())
	serverDone := make(chan error, 1)
	generator := &fakeGenerator{request: make(chan generationRequest, 1)}
	go func() {
		serverDone <- serveUnix(ctx, socketPath, generator, &bytes.Buffer{}, &bytes.Buffer{})
	}()
	waitForSocket(t, socketPath)
	info, err := os.Lstat(socketPath)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("socket permissions = %v; want 0600", info.Mode().Perm())
	}

	want := generationRequest{
		Text: "hello", Reference: "/tmp/reference.wav", ReferenceText: "reference",
		Output: outputPath, Steps: 4, Speed: 1, MinChars: 10,
	}
	result, connected, err := requestDaemon(context.Background(), socketPath, want)
	if err != nil {
		t.Fatal(err)
	}
	if !connected || result.Provider != "test" || result.DurationSeconds != 1 {
		t.Fatalf("unexpected daemon result: connected=%v result=%+v", connected, result)
	}
	if got := <-generator.request; got.Text != want.Text || got.Output != want.Output {
		t.Fatalf("daemon received unexpected request: %+v", got)
	}
	if data, err := os.ReadFile(outputPath); err != nil || string(data) != "fake wav" {
		t.Fatalf("unexpected output: data=%q err=%v", data, err)
	}

	cancel()
	select {
	case err := <-serverDone:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("daemon did not stop after cancellation")
	}
	if _, err := os.Lstat(socketPath); !os.IsNotExist(err) {
		t.Fatalf("socket was not removed after shutdown: %v", err)
	}
}

func TestRequestDaemonMissingSocket(t *testing.T) {
	result, connected, err := requestDaemon(context.Background(), filepath.Join(t.TempDir(), "missing.sock"), generationRequest{})
	if err != nil || connected || result != (generationResult{}) {
		t.Fatalf("requestDaemon() = %+v, %v, %v", result, connected, err)
	}
}

func TestRemoveStaleSocketRefusesRegularFile(t *testing.T) {
	name := filepath.Join(t.TempDir(), "isay.sock")
	if err := os.WriteFile(name, []byte("keep me"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := removeStaleSocket(name); err == nil {
		t.Fatal("removeStaleSocket() accepted a regular file")
	}
	if _, err := os.Stat(name); err != nil {
		t.Fatalf("regular file was removed: %v", err)
	}
}

func TestDefaultSocketPathEnvironment(t *testing.T) {
	want := filepath.Join(t.TempDir(), "custom.sock")
	t.Setenv("ISAY_SOCKET", want)
	if got := defaultSocketPath(); got != want {
		t.Fatalf("defaultSocketPath() = %q, want %q", got, want)
	}
}

func waitForSocket(t *testing.T, socketPath string) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if info, err := os.Lstat(socketPath); err == nil && info.Mode()&os.ModeSocket != 0 {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("socket %s was not created", socketPath)
}
