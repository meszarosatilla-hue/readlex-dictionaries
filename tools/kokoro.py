"""Kokoro (natural neural voices) for ReadLex – run in GitHub Actions.

  python3 tools/kokoro.py eval      sound samples + speed + intelligibility (Whisper) of Kokoro
                                    (full and int8 models) next to the Piper voices → kokoro-out/
  python3 tools/kokoro.py package VARIANT
                                    kokoro-v1_0.zip (model + voices.bin + tokens + English lexicons)
                                    and the Kokoro voices in voices.json → the "voices" release

The model is kokoro-multi-lang-v1_0 of sherpa-onnx (Kokoro-82M v1.0, hexgrad, Apache-2.0). The grades are
the "Overall Grade" of hexgrad's VOICES.md (quality and amount of the voice's training data).
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import wave
import zipfile

import numpy as np

TTS = 'https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/'
ASR = 'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/'
OURS = 'https://github.com/meszarosatilla-hue/readlex-dictionaries/releases/download/voices/'
PACK = 'kokoro-multi-lang-v1_0'
WORK = 'kokoro-work'
OUT = 'kokoro-out'

# (name, sid, lang, locale, gender, grade) – English voices graded C or better, and the voices of the other
# ReadLex languages the model has
VOICES = [
    ('af_heart', 3, 'en', 'en_US', 'f', 'A'),
    ('af_bella', 2, 'en', 'en_US', 'f', 'A-'),
    ('af_nicole', 6, 'en', 'en_US', 'f', 'B-'),
    ('af_aoede', 1, 'en', 'en_US', 'f', 'C+'),
    ('af_kore', 5, 'en', 'en_US', 'f', 'C+'),
    ('af_sarah', 9, 'en', 'en_US', 'f', 'C+'),
    ('am_fenrir', 14, 'en', 'en_US', 'm', 'C+'),
    ('am_michael', 16, 'en', 'en_US', 'm', 'C+'),
    ('am_puck', 18, 'en', 'en_US', 'm', 'C+'),
    ('bf_emma', 21, 'en', 'en_GB', 'f', 'B-'),
    ('bf_isabella', 22, 'en', 'en_GB', 'f', 'C'),
    ('bm_george', 26, 'en', 'en_GB', 'm', 'C'),
    ('bm_fable', 25, 'en', 'en_GB', 'm', 'C'),
    ('ef_dora', 28, 'es', 'es_ES', 'f', ''),
    ('em_alex', 29, 'es', 'es_ES', 'm', ''),
    ('ff_siwis', 30, 'fr', 'fr_FR', 'f', 'B-'),
    ('if_sara', 35, 'it', 'it_IT', 'f', 'C'),
    ('im_nicola', 36, 'it', 'it_IT', 'm', 'C'),
    ('pf_dora', 42, 'pt', 'pt_BR', 'f', ''),
    ('pm_alex', 43, 'pt', 'pt_BR', 'm', ''),
]

TEXT = {
    'en': ['"I don\'t think so," said Mr. Holmes, lighting his pipe with great care.',
           'The fog had settled over the quiet street like a heavy grey blanket, and nobody wanted to go outside.',
           'Have you ever wondered why the dog did nothing in the night?'],
    'es': ['Había una vez un viejo rey que tenía tres hijos y un hermoso jardín.',
           '¿Por qué no vienes conmigo a la playa mañana por la tarde?'],
    'fr': ['Il était une fois un vieux roi qui avait trois fils et un très beau jardin.',
           'Pourquoi ne viens-tu pas avec moi à la plage demain après-midi ?'],
    'it': ['C\'era una volta un vecchio re che aveva tre figli e un bellissimo giardino.',
           'Perché non vieni con me in spiaggia domani pomeriggio?'],
    'pt': ['Era uma vez um velho rei que tinha três filhos e um belo jardim.',
           'Por que você não vem comigo à praia amanhã à tarde?'],
}


def note(m):
    print(m, flush=True)
    if os.environ.get('GITHUB_ACTIONS'):
        print('::notice::' + m.replace('\n', ' '), flush=True)


def fetch(url, dest):
    if os.path.exists(dest):
        return dest
    print('download', url, flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'ReadLex'}), timeout=600) as r, \
            open(dest + '.part', 'wb') as f:
        shutil.copyfileobj(r, f, 1 << 20)
    os.rename(dest + '.part', dest)
    return dest


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def untar(path, into):
    with tarfile.open(path) as t:
        t.extractall(into, filter='data')


def kokoro_files():
    os.makedirs(WORK, exist_ok=True)
    d = os.path.join(WORK, PACK)
    if not os.path.isdir(d):
        untar(fetch(TTS + PACK + '.tar.bz2', os.path.join(WORK, PACK + '.tar.bz2')), WORK)
    return d


def our_espeak():
    d = os.path.join(WORK, 'espeak-ng-data')
    if not os.path.isdir(d):
        cat = json.load(open(fetch(OURS + 'voices.json', os.path.join(WORK, 'voices.json'))))
        z = fetch(OURS + cat['espeak']['file'], os.path.join(WORK, 'espeak.zip'))
        zipfile.ZipFile(z).extractall(WORK)
    return d


def quantize(d, variant):
    """int8 variants of the model (smaller and faster on phones); metadata kept for sherpa-onnx."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    src = os.path.join(d, 'model.onnx')
    if variant == 'fp32':
        return src
    dst = os.path.join(WORK, 'model.%s.onnx' % variant)
    if not os.path.exists(dst):
        if variant == 'int8mm':
            quantize_dynamic(src, dst, op_types_to_quantize=['MatMul', 'Gemm'], weight_type=QuantType.QInt8)
        elif variant == 'uint8all':
            quantize_dynamic(src, dst, weight_type=QuantType.QUInt8)
        else:
            raise SystemExit('unknown variant ' + variant)
        m = onnx.load(src, load_external_data=False)
        q = onnx.load(dst)
        del q.metadata_props[:]
        q.metadata_props.extend(m.metadata_props)
        onnx.save(q, dst)
    return dst


def kokoro_tts(d, model, lexicon, lang, threads=4):
    import sherpa_onnx
    k = dict(model=model, voices=os.path.join(d, 'voices.bin'), tokens=os.path.join(d, 'tokens.txt'),
             data_dir=our_espeak(), lexicon=lexicon)
    if lang:
        k['lang'] = lang
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(**k), num_threads=threads),
        max_num_sentences=1)
    return sherpa_onnx.OfflineTts(cfg)


def piper_tts(voice_id, threads=4):
    import sherpa_onnx
    cat = json.load(open(fetch(OURS + 'voices.json', os.path.join(WORK, 'voices.json'))))
    v = next(x for x in cat['voices'] if x['id'] == voice_id)
    vd = os.path.join(WORK, 'piper-' + voice_id)
    if not os.path.isdir(vd):
        zipfile.ZipFile(fetch(OURS + v['file'], vd + '.zip')).extractall(vd)
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=os.path.join(vd, 'model.onnx'), tokens=os.path.join(vd, 'tokens.txt'),
                                                       data_dir=our_espeak()),
            num_threads=threads),
        max_num_sentences=1)
    return sherpa_onnx.OfflineTts(cfg)


def whisper():
    import sherpa_onnx
    name = 'sherpa-onnx-whisper-base'
    d = os.path.join(WORK, name)
    if not os.path.isdir(d):
        untar(fetch(ASR + name + '.tar.bz2', os.path.join(WORK, name + '.tar.bz2')), WORK)
    enc = os.path.join(d, 'base-encoder.int8.onnx')
    dec = os.path.join(d, 'base-decoder.int8.onnx')
    tok = os.path.join(d, 'base-tokens.txt')
    cache = {}

    def recognize(samples, rate, lang):
        if lang not in cache:
            cache[lang] = sherpa_onnx.OfflineRecognizer.from_whisper(encoder=enc, decoder=dec, tokens=tok, language=lang,
                                                                     task='transcribe', num_threads=4)
        s = cache[lang].create_stream()
        s.accept_waveform(rate, samples)
        cache[lang].decode_stream(s)
        return s.result.text
    return recognize


def words(s):
    s = s.lower().replace('’', "'")
    return re.findall(r"[\w']+", s)


def wer(ref, hyp):
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / max(1, len(r))


def save(path, samples, rate, gap=0.25):
    """Sentences joined with a short pause, as a 16-bit wav, then mp3 for listening."""
    a = np.concatenate([np.concatenate([np.asarray(s, dtype=np.float32), np.zeros(int(rate * gap), np.float32)]) for s in samples])
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(a, -1, 1) * 32767).astype('<i2').tobytes())
    mp3 = path[:-4] + '.mp3'
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', path, '-b:a', '96k', mp3], check=True)
    os.remove(path)
    return mp3


def speak(tts, texts, sid=0):
    out, gen, dur, rate = [], 0.0, 0.0, 0
    for t in texts:
        t0 = time.time()
        a = tts.generate(t, sid=sid, speed=1.0)
        gen += time.time() - t0
        rate = a.sample_rate
        out.append(a.samples)
        dur += len(a.samples) / a.sample_rate
    return out, rate, gen / max(dur, 1e-6)


def evaluate():
    d = kokoro_files()
    os.makedirs(OUT, exist_ok=True)
    rec = whisper()
    rows = []

    def judge(label, lang, samples, rate, rtf, texts):
        hyp = ' '.join(rec(np.asarray(s, dtype=np.float32), rate, lang) for s in samples)
        e = wer(' '.join(texts), hyp)
        rows.append(dict(label=label, lang=lang, rtf=round(rtf, 3), wer=round(e, 3), heard=hyp.strip()))
        note('%-34s RTF %.2f  WER %.0f%%  | %s' % (label, rtf, e * 100, hyp.strip()[:120]))

    # the Piper voices of today, for comparison
    cat = json.load(open(fetch(OURS + 'voices.json', os.path.join(WORK, 'voices.json'))))
    for loc in ['en_US', 'en_GB', 'es_ES', 'fr_FR', 'it_IT', 'pt_BR']:
        for v in [x for x in cat['voices'] if x.get('locale') == loc][:2]:
            tts = piper_tts(v['id'])
            s, rate, rtf = speak(tts, TEXT[v['lang']])
            save(os.path.join(OUT, 'piper-%s.wav' % v['id']), s, rate)
            judge('piper ' + v['id'], v['lang'], s, rate, rtf, TEXT[v['lang']])
            del tts

    us = os.path.join(d, 'lexicon-us-en.txt')
    gb = os.path.join(d, 'lexicon-gb-en.txt')
    for variant in ['fp32', 'int8mm', 'uint8all']:
        try:
            model = quantize(d, variant)
        except Exception as e:
            note('%s: quantize failed: %r' % (variant, e))
            continue
        note('%s: %.0f MB' % (variant, os.path.getsize(model) / 1e6))
        for name, sid, lang, loc, g, grade in VOICES:
            if variant != 'fp32' and name not in ('af_heart', 'af_bella', 'am_michael', 'bf_emma', 'ef_dora', 'ff_siwis'):
                continue
            langs = [''] if lang == 'en' else ['', {'es': 'es', 'fr': 'fr-fr', 'it': 'it', 'pt': 'pt-br'}[lang]]
            for kl in langs:
                try:
                    tts = kokoro_tts(d, model, gb if loc == 'en_GB' else us, kl)
                    s, rate, rtf = speak(tts, TEXT[lang], sid)
                except Exception as e:
                    note('%s %s lang=%r failed: %r' % (variant, name, kl, e))
                    continue
                tag = '%s-%s%s' % (variant, name, ('-' + kl) if kl else '')
                if variant == 'fp32' or name in ('af_heart', 'bf_emma', 'ef_dora'):
                    save(os.path.join(OUT, 'kokoro-%s.wav' % tag), s, rate)
                judge('kokoro ' + tag, lang, s, rate, rtf, TEXT[lang])
                del tts
    json.dump(rows, open(os.path.join(OUT, 'report.json'), 'w'), indent=1, ensure_ascii=False)


def package(variant):
    d = kokoro_files()
    model = quantize(d, variant)
    name = 'kokoro-v1_0.zip'
    z = os.path.join(WORK, name)
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
        f.write(model, 'model.onnx')
        for n in ['voices.bin', 'tokens.txt', 'lexicon-us-en.txt', 'lexicon-gb-en.txt']:
            f.write(os.path.join(d, n), n)
    size, sha = os.path.getsize(z), sha256(z)
    cat = json.load(open(fetch(OURS + 'voices.json', os.path.join(WORK, 'voices.json'))))
    cat['voices'] = [v for v in cat['voices'] if v.get('engine') != 'kokoro']
    klang = {'es': 'es', 'fr': 'fr', 'it': 'it', 'pt': 'pt-br'}
    for vname, sid, lang, loc, g, grade in VOICES:
        cat['voices'].append(dict(
            id='kokoro-' + vname, engine='kokoro', sid=sid, lang=lang, locale=loc,
            name=vname.split('_', 1)[1].capitalize(), quality='natural', gender=g, grade=grade,
            klang=os.environ.get('KOKORO_LANG_' + lang.upper(), klang.get(lang, '')),
            lexicon='lexicon-gb-en.txt' if loc == 'en_GB' else ('lexicon-us-en.txt' if lang == 'en' else ''),
            file=name, size=size, sha256=sha))
    cat['kokoro'] = dict(file=name, size=size, sha256=sha, model=PACK, variant=variant)
    os.makedirs(OUT, exist_ok=True)
    shutil.copy(z, os.path.join(OUT, name))
    json.dump(cat, open(os.path.join(OUT, 'voices.json'), 'w'), indent=1, ensure_ascii=False)
    note('package %s: %.0f MB, %d Kokoro voices' % (variant, size / 1e6, len(VOICES)))


def eval_lang():
    """Which language code makes a non-English voice speak its language (French: fr / fr-fr / …)."""
    d = kokoro_files()
    rec = whisper()
    for name, sid, lang, loc, g, grade in VOICES:
        if lang == 'en':
            continue
        for kl in os.environ.get('KOKORO_TRY_' + lang.upper(), '').split():
            try:
                tts = kokoro_tts(d, os.path.join(d, 'model.onnx'), '', kl)
                s, rate, rtf = speak(tts, TEXT[lang], sid)
                if not sum(len(x) for x in s):
                    note('%s lang=%s: no sound' % (name, kl))
                    continue
                hyp = ' '.join(rec(np.asarray(x, dtype=np.float32), rate, lang) for x in s)
                note('%s lang=%s RTF %.2f WER %.0f%% | %s' % (name, kl, rtf, wer(' '.join(TEXT[lang]), hyp) * 100, hyp[:100]))
            except Exception as e:
                note('%s lang=%s failed: %r' % (name, kl, e))


if __name__ == '__main__':
    if sys.argv[1] == 'eval':
        evaluate()
    elif sys.argv[1] == 'eval-lang':
        eval_lang()
    else:
        package(sys.argv[2])
