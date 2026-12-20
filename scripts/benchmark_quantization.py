"""Experimental MPS W8A16 / W4A16 benchmark; does not change the CLI default.

Loads a temporary copy of the production worker and swaps only its two model
placement expressions for the quantizer. Guards detect loader changes. Uses
private PyTorch 2.8 MPS packed-weight APIs; no ONNX or TorchAO dependency.
"""
import argparse, contextlib, json, sys, time, types
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from benchmark_memory import memory, SHORT, LONG, SOURCE_REVISION

parser=argparse.ArgumentParser()
parser.add_argument('mode',choices=['int8','int4'])
parser.add_argument('--model-dir',type=Path,default=ROOT/'models')
parser.add_argument('--reference',type=Path,required=True)
parser.add_argument('--reference-text',required=True)
parser.add_argument('--output',type=Path,default=ROOT/'dist/quantization-experiment')
parser.add_argument('--threads',type=int,default=4)
parser.add_argument('--steps',type=int,default=4)
parser.add_argument('--min-chars',type=int,default=10)
args=parser.parse_args()
if not torch.backends.mps.is_available(): parser.error('This experiment requires Apple MPS.')
if min(args.threads,args.steps,args.min_chars)<1: parser.error('threads, steps and min-chars must be positive')
source=(ROOT/'scripts/torch_worker.py').read_text()
bits=int(args.mode[3:])
stats={'linear_layers':0,'fused_layers':0,'quantized_weight_elements':0}
assert source.count('self.model.eval().to(self.device)')==1, 'Worker model loader changed; update experiment adapter'
assert source.count('self.vocoder.eval().to(self.device)')==1, 'Worker vocoder loader changed; update experiment adapter'
source=source.replace('self.model.eval().to(self.device)','quantize_module(self.model,bits,self.device,stats)')
source=source.replace('self.vocoder.eval().to(self.device)','quantize_module(self.vocoder,bits,self.device,stats)')
module=types.ModuleType('quantization_experiment_worker')
exec(compile((ROOT/'scripts/quantized_linear.py').read_text(),str(ROOT/'scripts/quantized_linear.py'),'exec'),module.__dict__)
module.__dict__.update(bits=bits,stats=stats)
exec(compile(source,str(ROOT/'scripts/torch_worker.py'),'exec'),module.__dict__)
stages=[]
with contextlib.redirect_stdout(sys.stderr):
    started=time.perf_counter()
    worker=module.Worker(argparse.Namespace(source_dir=str(args.model_dir/('ZipVoice-'+SOURCE_REVISION)),model_dir=str(args.model_dir),device='mps',threads=args.threads))
    # Fourier reconstruction requires float32/complex64 on MPS. Keep the
    # convolution/linear backbone in autocast, and promote the predicted STFT
    # coefficients before complex arithmetic and the inverse FFT.
    worker.vocoder.head.out.register_forward_hook(lambda mod,inputs,value:value.float())
    worker.vocoder.head.istft.float()
    worker.sync()
    torch.mps.empty_cache()
    weight_bytes=sum(p.numel()*p.element_size() for net in [worker.model,worker.vocoder] for p in list(net.parameters())+list(net.buffers()))
    dtypes=sorted(set(str(p.dtype) for net in [worker.model,worker.vocoder] for p in net.parameters()))
    stages.append(dict(stage='model_ready',load_seconds=time.perf_counter()-started,weight_bytes=weight_bytes,parameter_dtypes=dtypes,quantization=stats,**memory(torch,'mps')))
    out=args.output/args.mode
    out.mkdir(parents=True,exist_ok=True)
    for label,text in [('short_1',SHORT),('short_2',SHORT),('long_1',LONG),('long_2',LONG)]:
        with torch.autocast('mps',dtype=torch.float16):
            result=worker.generate(dict(text=text,reference=str(args.reference),reference_text=args.reference_text,output=str(out/(label+'.wav')),steps=args.steps,speed=1,min_chars=args.min_chars))
        data,sr=worker.soundfile.read(out/(label+'.wav'))
        import numpy as np
        audio_stats=dict(finite=bool(np.isfinite(data).all()),rms=float(np.sqrt((data*data).mean())),max_abs=float(abs(data).max()),sample_rate=sr)
        assert audio_stats['finite'] and audio_stats['rms']>0.001 and sr==24000,audio_stats
        stages.append(dict(stage=label,result=result,audio=audio_stats,**memory(torch,'mps')))
        print(label,stages[-1],file=sys.stderr,flush=True)
report=dict(mode=args.mode,torch=torch.__version__,device='mps',steps=args.steps,threads=args.threads,min_chars=args.min_chars,stages=stages)
(out/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False),flush=True)
