# SAWT RIM V3 — shared generation and denoising code
import hashlib, json, random, subprocess, tempfile, shutil
from pathlib import Path
import numpy as np
import soundfile as sf

BASE_ID_V3='k2-fsa/OmniVoice'
BASE_REV_V3='3fc979d1cd72492cd679c5ac2611e0d7ac047ba1'
UPSTREAM_V3='4d5ed0f0621507e8aebd4560bde316549e85c553'
HF_REPO_V3='oubeida/sawt-rim-hassaniya'
GH_REPO_V3='oubeida-aryan/SAWT-RIM'
BRANCH_V3='v3'

# User-reviewed wording; selective diacritics and sentence boundaries are experimental.
TEXT_A='''لاهي نِتْكَلَّم بالحَسّانية، ثم بعد ذاك.
ثم بعد ذاك، ملي لاهي نتكلمو بلسنتنا لخرا.
اللّي هي التكرورية، والسرگلاوية، والولفية، ياك يساو الشعب الموريتاني بإطلاقه، فهم هاذي المسألة اللي شادين خبارها ظرك.
اللي هو استقلالنا، خروج فظتنا هاذي اللي ينگالها لُوگية.
الاستقلال السياسي وحدو ماهو كافي، لعاد ما معاه استقلالنا الثقافي والاقتصادي.
وذوك الحمد الله، اليوم احصلنا اعليهم.
اللّي ما گدينا انعدلوه فميدانهم، إلا عجز منا.
ماهو بعد ان تلا خالگ حد يگد يعود حايل بيننا معا شي يالا نعدلوه ما عدلناه.'''
TEXT_B=TEXT_A.replace('اللّي ما گدينا انعدلوه فميدانهم، إلا عجز منا.','اللِّي ما گْدَيْنا انْعَدْلُوه فْمِيدانْهُم، إلّا عَجْز مِنّا.').replace('ماهو بعد ان تلا خالگ حد يگد يعود حايل بيننا معا شي يالا نعدلوه ما عدلناه.','ماهُو بَعْد انْ تَلَا خالِگ حَدْ يِگَدْ يعود حايِل بَيْنَنا مَعَا شِي يَالَا نْعَدْلُوه ما عَدَلْناه.')
PROFILES={'A':{'seed':43,'speed':.95,'num_step':64,'guidance_scale':2.0},'B':{'seed':66,'speed':.92,'num_step':64,'guidance_scale':2.0}}
FILTERS={'reference':'highpass=f=65,afftdn=nr=18:nf=-45:tn=1:gs=8', 'deep':'highpass=f=65,afftdn=nr=18:nf=-45:tn=1:gs=8', 'gentle':'highpass=f=65,afftdn=nr=10:nf=-48:tn=1:gs=5'}

def v3c_hash(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def v3c_json(p,obj):
    p=Path(p); tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); tmp.replace(p)

def v3c_check(p,minimum=0):
    y,sr=sf.read(str(p),dtype='float32')
    if sr!=24000 or y.ndim!=1 or not y.size or not np.isfinite(y).all() or np.max(np.abs(y))<1e-5: raise ValueError('Invalid 24 kHz mono audio: '+str(p))
    if len(y)/sr<minimum: raise ValueError(f'Under {minimum} seconds: {p}')
    return y,sr

def v3c_clean(src,dest,mode='deep'):
    # Adaptive FFT denoiser; no pitch or tempo processing, no inserted internal silence.
    src,dest=Path(src),Path(dest); dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        tmp=Path(t)/'filtered.wav'
        subprocess.run(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y','-i',str(src),'-af',FILTERS[mode],'-ac','1','-ar','24000','-c:a','pcm_f32le',str(tmp)],check=True)
        y,sr=v3c_check(tmp); peak=float(np.max(np.abs(y))); gain=min(2.,.82/peak)
        # Very short edge fade, never trim spoken material.
        n=min(round(.003*sr),len(y)//4)
        if n>1: y[:n]*=np.linspace(0,1,n); y[-n:]*=np.linspace(1,0,n)
        sf.write(str(dest),y*gain,sr,subtype='PCM_16')
    v3c_check(dest)
    return {'mode':mode,'filter':FILTERS[mode],'gain':gain,'edge_fade_ms':3,'tempo_processing':False,'internal_silence_inserted':False}

def v3c_generate_raw(model,ref,rt,text,profile,out):
    import torch
    seed=int(profile['seed']); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    prompt=model.create_voice_clone_prompt(ref_audio=str(ref),ref_text=rt)
    opts={k:v for k,v in profile.items() if k!='seed'}
    with torch.inference_mode(): z=model.generate(text=text,voice_clone_prompt=prompt,**opts)[0]
    if isinstance(z,torch.Tensor): z=z.detach().float().cpu().numpy()
    y=np.asarray(z,dtype=np.float32).squeeze()
    if y.ndim!=1 or not y.size or not np.isfinite(y).all() or np.max(np.abs(y))<1e-5: raise ValueError('Invalid synthesis')
    y*=min(1.,.95/float(np.max(np.abs(y))))
    sf.write(str(out),y,int(model.sampling_rate),subtype='PCM_16'); v3c_check(out)
    return Path(out)

if __name__=='__main__':
    import argparse, torch
    from huggingface_hub import snapshot_download
    from omnivoice.models.omnivoice import OmniVoice
    from omnivoice.utils.lora import load_lora_adapter
    root=Path(__file__).resolve().parent
    cfg=json.loads((root/'speech.json').read_text(encoding='utf-8'))
    p=argparse.ArgumentParser(description='SAWT RIM V3 — synthetic historical reconstruction')
    p.add_argument('--ref-audio',type=Path,required=True,help='Authorized original reference audio, before denoising')
    p.add_argument('--ref-text',type=Path,required=True,help='Exact transcript of reference clip')
    p.add_argument('--output',type=Path,default=Path('generated_speech.wav'))
    p.add_argument('--text',help='Optional new text')
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    adapter=root/'adapter'
    if not (adapter/'adapter_model.safetensors').exists(): adapter=Path(snapshot_download(HF_REPO_V3,revision=BRANCH_V3,allow_patterns=['adapter/*']))/'adapter'
    if v3c_hash(adapter/'adapter_model.safetensors')!=cfg['adapter_sha256']: raise ValueError('Adapter mismatch')
    if v3c_hash(a.ref_audio)!=cfg['reference']['original_sha256']: print('Different reference; results will differ.')
    base=snapshot_download(BASE_ID_V3,revision=BASE_REV_V3)
    model=OmniVoice.from_pretrained(base,device_map=a.device,dtype=torch.float16 if a.device.startswith('cuda') else torch.float32)
    model=load_lora_adapter(model,str(adapter)); model.eval()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        ref=Path(t)/'reference.wav'; raw=Path(t)/'raw.wav'
        if cfg['reference']['cleaned']: v3c_clean(a.ref_audio,ref,'reference')
        else: ref=a.ref_audio
        v3c_generate_raw(model,ref,a.ref_text.read_text(encoding='utf-8').strip(),a.text or cfg['text'],cfg['profile'],raw)
        v3c_clean(raw,a.output,cfg['mastering']['mode'])
    print(a.output,sf.info(str(a.output)).duration,'seconds')
