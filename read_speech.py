import hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
import soundfile as sf
SEED_RUNNER = '''import sys,random,numpy as np,torch
seed_arg=sys.argv.pop(1)
if seed_arg != "None":
    seed=int(seed_arg); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
from omnivoice.cli.infer import main
main()
'''

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def valid_audio(path,min_seconds=0):
    y,sr=sf.read(str(path),dtype='float32',always_2d=True)
    if not len(y) or not np.isfinite(y).all() or np.max(np.abs(y))<1e-5: raise ValueError('Silent or invalid audio: '+str(path))
    if len(y)/sr<min_seconds: raise ValueError(f'Audio shorter than {min_seconds} s: {path}')
    return y,sr

def generate(base,adapter,ref,ref_text,text,profile,out,device='cuda:0'):
    out=Path(out); tmp=out.with_name(out.stem+'.working.wav')
    tmp.unlink(missing_ok=True)
    args=[sys.executable,'-c',SEED_RUNNER,str(profile['seed']), '--model',str(base),'--lora_adapter',str(adapter),'--text',text,'--ref_audio',str(ref),'--ref_text',ref_text,'--output',str(tmp),'--device',device,'--num_step',str(profile['num_step']),'--guidance_scale',str(profile['guidance_scale']),'--speed',str(profile['speed'])]
    subprocess.run(args,check=True)
    valid_audio(tmp); tmp.replace(out)
    return out

def master(source,dest,mode):
    # No independent segment cuts; no forced time stretching.
    y,sr=valid_audio(source)
    y=y.mean(axis=1)
    if mode=='gentle':
        # Mild filtering only, optional: judge by listening.
        temp=Path(dest).with_suffix('.filter.wav')
        subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y','-i',str(source),'-af','highpass=f=65,afftdn=nr=4:nf=-45','-ac','1','-c:a','pcm_f32le',str(temp)],check=True)
        y,sr=valid_audio(temp); y=y.mean(axis=1); temp.unlink()
    # Do not boost quieter speech unnecessarily; attenuate only above target peak.
    peak=float(np.max(np.abs(y))); y=y*min(1.,.92/max(peak,1e-8))
    sf.write(str(dest),y,sr,subtype='PCM_16')
    valid_audio(dest)
    return Path(dest)

def main():
    import argparse
    from huggingface_hub import snapshot_download
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description="SAWT RIM V2 continuous Hassaniya speech reader")
    p.add_argument('--hf-repo'); p.add_argument('--ref-audio',type=Path); p.add_argument('--ref-text',type=Path,help='UTF-8 exact reference transcript file')
    p.add_argument('--text'); p.add_argument('--device',default='cuda:0'); p.add_argument('--output',type=Path,default=Path('generated_speech.wav'))
    a=p.parse_args(); cfg=json.loads((root/'speech.json').read_text(encoding='utf-8')); lock=json.loads((root/'source_lock.json').read_text())
    adapter=root/'adapter'
    if not (adapter/'adapter_model.safetensors').is_file():
        repo=a.hf_repo or cfg.get('hf_repo')
        if not repo: p.error('Pass --hf-repo USER/REPO.')
        adapter=Path(snapshot_download(repo,allow_patterns=['adapter/*']))/'adapter'
    ref=a.ref_audio or root/'reference/reference.wav'; rt=a.ref_text or root/'reference/reference.txt'
    if not ref.is_file() or not rt.is_file(): p.error('Supply a consented reference audio and exact transcript with --ref-audio and --ref-text.')
    if digest(ref)!=cfg['reference_sha256']: print('NOTE: reference differs from the competition reference; output will differ.')
    base=snapshot_download(lock['settings']['base'],revision=lock['base_revision'])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    raw=a.output.with_name(a.output.stem+'.raw.wav')
    generate(base,adapter,ref,rt.read_text(encoding='utf-8').strip(),a.text or cfg['text'],cfg['profile'],raw,a.device)
    if cfg['mastering']=='none': raw.replace(a.output)
    else: master(raw,a.output,cfg['mastering']); raw.unlink(missing_ok=True)
    print('Saved',a.output,'duration',sf.info(a.output).duration,'seconds')
if __name__=='__main__': main()
