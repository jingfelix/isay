package app

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/jingfelix/isay/internal/models"
	sherpa "github.com/k2-fsa/sherpa-onnx-go/sherpa_onnx"
)

const usage = `isay clones a voice from a reference WAV and synthesizes speech locally.

Usage:
  isay setup [options]
  isay synthesize [options] <text>
  isay [options] <text>

Setup options:
  --model-dir DIR        model directory (default: $ISAY_MODEL_DIR or ./models)
  --force                download models again

Synthesis options:
  -r, --reference FILE   reference mono WAV file (required)
  --reference-text TEXT  exact transcript of the reference WAV (required)
  -o, --output FILE      output WAV file (default: output.wav)
  --text TEXT            text to synthesize (alternative to positional text)
  --model-dir DIR        model directory (default: $ISAY_MODEL_DIR or ./models)
  --provider NAME        auto, coreml, cpu, or cuda (default: auto)
  --threads N            inference threads (default: up to 4)
  --steps N              ZipVoice flow-matching steps (default: 4)
  --speed NUMBER         speech speed (default: 1.0)
  --min-chars N          minimum characters per sentence chunk (default: 10)
  --debug                enable sherpa-onnx debug logging

Examples:
  isay setup
  isay -r reference.wav --reference-text "参考音频的准确转录" \
    -o greeting.wav "你好，这是由 isay 生成的语音。"
`

// Run executes the CLI and returns a process exit code.
func Run(ctx context.Context, args []string, stdout, stderr io.Writer, version string) int {
	if len(args) == 0 {
		fmt.Fprint(stderr, usage)
		return 2
	}

	switch args[0] {
	case "help", "-h", "--help":
		fmt.Fprint(stdout, usage)
		return 0
	case "version", "--version":
		fmt.Fprintf(stdout, "isay %s\n", version)
		return 0
	case "setup":
		if err := runSetup(ctx, args[1:], stdout, stderr); err != nil {
			fmt.Fprintf(stderr, "isay: %v\n", err)
			return 1
		}
		return 0
	case "synthesize", "say":
		args = args[1:]
	}

	if err := runSynthesize(ctx, args, stderr); err != nil {
		fmt.Fprintf(stderr, "isay: %v\n", err)
		return 1
	}
	return 0
}

func runSetup(ctx context.Context, args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("setup", flag.ContinueOnError)
	fs.SetOutput(stderr)
	modelDir := defaultModelDir()
	force := false
	fs.StringVar(&modelDir, "model-dir", modelDir, "model directory")
	fs.BoolVar(&force, "force", false, "download models again")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("setup accepts no positional arguments")
	}
	return models.Setup(ctx, modelDir, force, stdout)
}

type synthOptions struct {
	reference     string
	referenceText string
	output        string
	text          string
	modelDir      string
	provider      string
	threads       int
	steps         int
	speed         float64
	minChars      int
	debug         bool
}

func runSynthesize(ctx context.Context, args []string, stderr io.Writer) error {
	opts, err := parseSynthOptions(args, stderr)
	if err != nil {
		return err
	}
	if err := validateSynthOptions(opts); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}

	paths := models.Resolve(opts.modelDir)
	if err := paths.Validate(); err != nil {
		return fmt.Errorf("models are not ready: %w (run `isay setup --model-dir %q`)", err, opts.modelDir)
	}

	wave := sherpa.ReadWave(opts.reference)
	if wave == nil {
		return fmt.Errorf("could not read reference WAV %q; use a non-empty PCM WAV file", opts.reference)
	}

	tts, provider, err := createTTS(paths, opts, stderr)
	if err != nil {
		return err
	}
	defer sherpa.DeleteOfflineTts(tts)
	fmt.Fprintf(stderr, "Using %s provider; reference: %.2fs at %d Hz\n", provider, float64(len(wave.Samples))/float64(wave.SampleRate), wave.SampleRate)

	extra, err := json.Marshal(map[string]int{"min_char_in_sentence": opts.minChars})
	if err != nil {
		return fmt.Errorf("build generation config: %w", err)
	}
	generation := sherpa.GenerationConfig{
		Speed:               float32(opts.speed),
		ReferenceAudio:      wave.Samples,
		ReferenceSampleRate: wave.SampleRate,
		ReferenceText:       opts.referenceText,
		NumSteps:            opts.steps,
		Extra:               extra,
	}

	if err := os.MkdirAll(filepath.Dir(opts.output), 0o755); err != nil {
		return fmt.Errorf("create output directory: %w", err)
	}
	started := time.Now()
	lastProgress := -10
	audio := tts.GenerateWithConfig(opts.text, &generation, func(_ []float32, progress float32) bool {
		percent := int(progress * 100)
		if percent >= lastProgress+10 || percent == 100 {
			fmt.Fprintf(stderr, "Generating… %d%%\n", percent)
			lastProgress = percent
		}
		return ctx.Err() == nil
	})
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("generation canceled: %w", err)
	}
	if audio == nil || len(audio.Samples) == 0 {
		return errors.New("speech generation failed")
	}
	if !audio.Save(opts.output) {
		return fmt.Errorf("could not save output WAV %q", opts.output)
	}

	elapsed := time.Since(started)
	duration := float64(len(audio.Samples)) / float64(audio.SampleRate)
	rtf := elapsed.Seconds() / duration
	fmt.Fprintf(stderr, "Saved %s (%.2fs audio, generated in %s, RTF %.3f)\n", opts.output, duration, elapsed.Round(time.Millisecond), rtf)
	return nil
}

func parseSynthOptions(args []string, stderr io.Writer) (synthOptions, error) {
	opts := synthOptions{
		output:   "output.wav",
		modelDir: defaultModelDir(),
		provider: "auto",
		threads:  defaultThreads(),
		steps:    4,
		speed:    1,
		minChars: 10,
	}
	fs := flag.NewFlagSet("synthesize", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.StringVar(&opts.reference, "reference", "", "reference WAV file")
	fs.StringVar(&opts.reference, "r", "", "reference WAV file")
	fs.StringVar(&opts.referenceText, "reference-text", "", "reference WAV transcript")
	fs.StringVar(&opts.output, "output", opts.output, "output WAV file")
	fs.StringVar(&opts.output, "o", opts.output, "output WAV file")
	fs.StringVar(&opts.text, "text", "", "text to synthesize")
	fs.StringVar(&opts.modelDir, "model-dir", opts.modelDir, "model directory")
	fs.StringVar(&opts.provider, "provider", opts.provider, "execution provider")
	fs.IntVar(&opts.threads, "threads", opts.threads, "inference threads")
	fs.IntVar(&opts.steps, "steps", opts.steps, "flow-matching steps")
	fs.Float64Var(&opts.speed, "speed", opts.speed, "speech speed")
	fs.IntVar(&opts.minChars, "min-chars", opts.minChars, "minimum characters per sentence chunk")
	fs.BoolVar(&opts.debug, "debug", false, "enable sherpa-onnx debug logging")
	if err := fs.Parse(args); err != nil {
		return synthOptions{}, err
	}
	if opts.text != "" && fs.NArg() != 0 {
		return synthOptions{}, errors.New("provide text with either --text or positional arguments, not both")
	}
	if opts.text == "" {
		opts.text = strings.Join(fs.Args(), " ")
	}
	return opts, nil
}

func validateSynthOptions(opts synthOptions) error {
	if strings.TrimSpace(opts.reference) == "" {
		return errors.New("--reference is required")
	}
	info, err := os.Stat(opts.reference)
	if err != nil {
		return fmt.Errorf("reference WAV: %w", err)
	}
	if !info.Mode().IsRegular() || info.Size() == 0 {
		return fmt.Errorf("reference WAV is not a non-empty regular file: %s", opts.reference)
	}
	if strings.TrimSpace(opts.referenceText) == "" {
		return errors.New("--reference-text is required and must exactly match the reference WAV")
	}
	if strings.TrimSpace(opts.text) == "" {
		return errors.New("text to synthesize is required")
	}
	if strings.TrimSpace(opts.output) == "" {
		return errors.New("--output cannot be empty")
	}
	if opts.threads < 1 {
		return errors.New("--threads must be at least 1")
	}
	if opts.steps < 1 {
		return errors.New("--steps must be at least 1")
	}
	if opts.speed <= 0 {
		return errors.New("--speed must be greater than 0")
	}
	if opts.minChars < 1 {
		return errors.New("--min-chars must be at least 1")
	}
	switch opts.provider {
	case "auto", "cpu", "coreml", "cuda":
	default:
		return fmt.Errorf("unsupported provider %q; use auto, coreml, cpu, or cuda", opts.provider)
	}
	return nil
}

func createTTS(paths models.Paths, opts synthOptions, stderr io.Writer) (*sherpa.OfflineTts, string, error) {
	providers := []string{opts.provider}
	if opts.provider == "auto" {
		providers = []string{"cpu"}
		if runtime.GOOS == "darwin" {
			providers = []string{"coreml", "cpu"}
		}
	}

	for i, provider := range providers {
		config := sherpa.OfflineTtsConfig{}
		config.Model.Zipvoice.Encoder = paths.Encoder
		config.Model.Zipvoice.Decoder = paths.Decoder
		config.Model.Zipvoice.DataDir = paths.DataDir
		config.Model.Zipvoice.Lexicon = paths.Lexicon
		config.Model.Zipvoice.Tokens = paths.Tokens
		config.Model.Zipvoice.Vocoder = paths.Vocoder
		config.Model.NumThreads = opts.threads
		config.Model.Provider = provider
		if opts.debug {
			config.Model.Debug = 1
		}
		config.MaxNumSentences = 1

		fmt.Fprintf(stderr, "Loading ZipVoice with %s provider…\n", provider)
		tts := sherpa.NewOfflineTts(&config)
		if tts != nil {
			return tts, provider, nil
		}
		if i+1 < len(providers) {
			fmt.Fprintf(stderr, "%s provider unavailable; falling back to %s\n", provider, providers[i+1])
		}
	}
	return nil, "", fmt.Errorf("could not initialize ZipVoice with provider %q", opts.provider)
}

func defaultModelDir() string {
	if value := strings.TrimSpace(os.Getenv("ISAY_MODEL_DIR")); value != "" {
		return value
	}
	return "models"
}

func defaultThreads() int {
	n := runtime.NumCPU()
	if n > 4 {
		return 4
	}
	if n < 1 {
		return 1
	}
	return n
}
