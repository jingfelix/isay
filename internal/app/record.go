package app

import (
	"bufio"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/jingfelix/isay/internal/recorder"
)

type recordOptions struct {
	output     string
	duration   time.Duration
	sampleRate int
	channels   int
	force      bool
}

func runRecord(ctx context.Context, args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	opts, err := parseRecordOptions(args, stderr)
	if err != nil {
		return err
	}
	if err := validateRecordOptions(opts, stdin); err != nil {
		return err
	}
	if !recorder.Supported() {
		return errors.New("native recording is currently supported only on macOS")
	}

	outputPath, err := filepath.Abs(opts.output)
	if err != nil {
		return fmt.Errorf("resolve recording output: %w", err)
	}
	if err := os.MkdirAll(filepath.Dir(outputPath), 0o755); err != nil {
		return fmt.Errorf("create recording directory: %w", err)
	}
	if info, statErr := os.Lstat(outputPath); statErr == nil {
		if !opts.force {
			return fmt.Errorf("output already exists: %s (use --force to replace it)", outputPath)
		}
		if !info.Mode().IsRegular() {
			return fmt.Errorf("refusing to replace non-regular output: %s", outputPath)
		}
	} else if !errors.Is(statErr, os.ErrNotExist) {
		return fmt.Errorf("inspect recording output: %w", statErr)
	}

	temporary, err := os.CreateTemp(filepath.Dir(outputPath), ".isay-recording-*.wav")
	if err != nil {
		return fmt.Errorf("create temporary recording: %w", err)
	}
	temporaryPath := temporary.Name()
	if err := temporary.Close(); err != nil {
		os.Remove(temporaryPath)
		return fmt.Errorf("close temporary recording: %w", err)
	}
	if err := os.Remove(temporaryPath); err != nil {
		return fmt.Errorf("prepare temporary recording: %w", err)
	}
	installed := false
	defer func() {
		if !installed {
			os.Remove(temporaryPath)
		}
	}()

	session, err := recorder.Start(temporaryPath, opts.sampleRate, opts.channels)
	if err != nil {
		return fmt.Errorf("start recording: %w", err)
	}
	started := time.Now()
	fmt.Fprintf(stdout, "Recording from the default microphone (%d Hz, %d channel, 16-bit PCM)…\n", opts.sampleRate, opts.channels)

	if opts.duration > 0 {
		fmt.Fprintf(stdout, "Recording for %s; press Ctrl-C to stop early.\n", opts.duration)
		timer := time.NewTimer(opts.duration)
		select {
		case <-ctx.Done():
			if !timer.Stop() {
				<-timer.C
			}
		case <-timer.C:
		}
	} else {
		fmt.Fprintln(stdout, "Press Enter or Ctrl-C to stop recording.")
		inputDone := make(chan struct{})
		go func() {
			_, _ = bufio.NewReader(stdin).ReadString('\n')
			close(inputDone)
		}()
		select {
		case <-ctx.Done():
		case <-inputDone:
		}
	}

	if err := session.Stop(); err != nil {
		return fmt.Errorf("stop recording: %w", err)
	}
	if err := validateRecordedWAV(temporaryPath); err != nil {
		return err
	}
	if err := os.Rename(temporaryPath, outputPath); err != nil {
		return fmt.Errorf("install recording at %s: %w", outputPath, err)
	}
	installed = true
	fmt.Fprintf(stdout, "Saved %s (recorded for %s)\n", outputPath, time.Since(started).Round(time.Millisecond))
	return nil
}

func parseRecordOptions(args []string, stderr io.Writer) (recordOptions, error) {
	opts := recordOptions{sampleRate: 48000, channels: 1}
	fs := flag.NewFlagSet("record", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.StringVar(&opts.output, "output", "", "output WAV file")
	fs.StringVar(&opts.output, "o", "", "output WAV file")
	fs.DurationVar(&opts.duration, "duration", 0, "recording duration, such as 10s")
	fs.IntVar(&opts.sampleRate, "sample-rate", opts.sampleRate, "sample rate in Hz")
	fs.IntVar(&opts.channels, "channels", opts.channels, "number of channels (1 or 2)")
	fs.BoolVar(&opts.force, "force", false, "replace an existing output file")
	if err := fs.Parse(args); err != nil {
		return recordOptions{}, err
	}
	if fs.NArg() != 0 {
		return recordOptions{}, errors.New("record accepts no positional arguments")
	}
	return opts, nil
}

func validateRecordOptions(opts recordOptions, stdin io.Reader) error {
	if strings.TrimSpace(opts.output) == "" {
		return errors.New("record requires -o or --output")
	}
	if !strings.EqualFold(filepath.Ext(opts.output), ".wav") {
		return errors.New("recording output must use the .wav extension")
	}
	if opts.duration < 0 {
		return errors.New("--duration cannot be negative")
	}
	if opts.sampleRate < 8000 || opts.sampleRate > 192000 {
		return errors.New("--sample-rate must be between 8000 and 192000 Hz")
	}
	if opts.channels < 1 || opts.channels > 2 {
		return errors.New("--channels must be 1 or 2")
	}
	if opts.duration == 0 && !interactiveInput(stdin) {
		return errors.New("interactive recording requires a terminal; use --duration when stdin is redirected")
	}
	return nil
}

func interactiveInput(input io.Reader) bool {
	file, ok := input.(*os.File)
	if !ok {
		return false
	}
	info, err := file.Stat()
	return err == nil && info.Mode()&os.ModeCharDevice != 0
}

func validateRecordedWAV(path string) error {
	file, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("open recorded WAV: %w", err)
	}
	defer file.Close()
	header := make([]byte, 12)
	if _, err := io.ReadFull(file, header); err != nil {
		return fmt.Errorf("recorded WAV is incomplete: %w", err)
	}
	if string(header[:4]) != "RIFF" || string(header[8:]) != "WAVE" {
		return errors.New("AVFoundation produced an invalid WAV file")
	}
	return nil
}
