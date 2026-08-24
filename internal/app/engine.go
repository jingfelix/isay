package app

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"runtime"
	"sync"
	"time"

	"github.com/jingfelix/isay/internal/models"
	sherpa "github.com/k2-fsa/sherpa-onnx-go/sherpa_onnx"
)

type generationRequest struct {
	Text          string  `json:"text"`
	Reference     string  `json:"reference"`
	ReferenceText string  `json:"reference_text"`
	Output        string  `json:"output"`
	Steps         int     `json:"steps"`
	Speed         float64 `json:"speed"`
	MinChars      int     `json:"min_chars"`
}

type generationResult struct {
	Provider        string  `json:"provider"`
	SampleRate      int     `json:"sample_rate"`
	NumSamples      int     `json:"num_samples"`
	DurationSeconds float64 `json:"duration_seconds"`
	ElapsedMillis   int64   `json:"elapsed_millis"`
	RTF             float64 `json:"rtf"`
}

type synthesisEngine struct {
	tts      *sherpa.OfflineTts
	provider string
	mu       sync.Mutex
}

func newSynthesisEngine(paths models.Paths, opts synthOptions, logOutput io.Writer) (*synthesisEngine, error) {
	tts, provider, err := createTTS(paths, opts, logOutput)
	if err != nil {
		return nil, err
	}
	return &synthesisEngine{tts: tts, provider: provider}, nil
}

func (e *synthesisEngine) Close() {
	if e.tts != nil {
		sherpa.DeleteOfflineTts(e.tts)
		e.tts = nil
	}
}

// Generate serializes access to the underlying sherpa-onnx session. Its
// thread-safety is not guaranteed, and parallel Core ML inference is unlikely
// to improve latency for this model.
func (e *synthesisEngine) Generate(ctx context.Context, req generationRequest, progressOutput io.Writer) (generationResult, error) {
	e.mu.Lock()
	defer e.mu.Unlock()

	if err := ctx.Err(); err != nil {
		return generationResult{}, err
	}
	wave := sherpa.ReadWave(req.Reference)
	if wave == nil {
		return generationResult{}, fmt.Errorf("could not read reference WAV %q; use a non-empty PCM WAV file", req.Reference)
	}
	fmt.Fprintf(progressOutput, "Using %s provider; reference: %.2fs at %d Hz\n", e.provider, float64(len(wave.Samples))/float64(wave.SampleRate), wave.SampleRate)

	extra, err := json.Marshal(map[string]int{"min_char_in_sentence": req.MinChars})
	if err != nil {
		return generationResult{}, fmt.Errorf("build generation config: %w", err)
	}
	generation := sherpa.GenerationConfig{
		Speed:               float32(req.Speed),
		ReferenceAudio:      wave.Samples,
		ReferenceSampleRate: wave.SampleRate,
		ReferenceText:       req.ReferenceText,
		NumSteps:            req.Steps,
		Extra:               extra,
	}

	started := time.Now()
	lastProgress := -10
	audio := e.tts.GenerateWithConfig(req.Text, &generation, func(_ []float32, progress float32) bool {
		percent := int(progress * 100)
		if percent >= lastProgress+10 || percent == 100 {
			fmt.Fprintf(progressOutput, "Generating… %d%%\n", percent)
			lastProgress = percent
		}
		return ctx.Err() == nil
	})
	if err := ctx.Err(); err != nil {
		return generationResult{}, fmt.Errorf("generation canceled: %w", err)
	}
	if audio == nil || len(audio.Samples) == 0 {
		return generationResult{}, errors.New("speech generation failed")
	}
	if !audio.Save(req.Output) {
		return generationResult{}, fmt.Errorf("could not write generated WAV %q", req.Output)
	}

	elapsed := time.Since(started)
	duration := float64(len(audio.Samples)) / float64(audio.SampleRate)
	return generationResult{
		Provider:        e.provider,
		SampleRate:      audio.SampleRate,
		NumSamples:      len(audio.Samples),
		DurationSeconds: duration,
		ElapsedMillis:   elapsed.Milliseconds(),
		RTF:             elapsed.Seconds() / duration,
	}, nil
}

func createTTS(paths models.Paths, opts synthOptions, logOutput io.Writer) (*sherpa.OfflineTts, string, error) {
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

		fmt.Fprintf(logOutput, "Loading ZipVoice with %s provider…\n", provider)
		tts := sherpa.NewOfflineTts(&config)
		if tts != nil {
			return tts, provider, nil
		}
		if i+1 < len(providers) {
			fmt.Fprintf(logOutput, "%s provider unavailable; falling back to %s\n", provider, providers[i+1])
		}
	}
	return nil, "", fmt.Errorf("could not initialize ZipVoice with provider %q", opts.provider)
}
