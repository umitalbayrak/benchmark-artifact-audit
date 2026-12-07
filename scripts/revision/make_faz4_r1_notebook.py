"""Revizyon R1: Colab defteri üreticisi.
Kullanım: python make_faz4_r1_notebook.py Faz4_R1.ipynb
Eğitim ayarları faz4 defteriyle (make_faz4_notebook.py) aynıdır; yalnızca epoch sayısı / eğitim kümesi değişir."""
import json, sys

INTRO = """# Faz 4 R1 — revizyon deneyleri (BERTurk ve XLM-R)

**Ne yapmanız gerekiyor:**

1. Colab'a **faz4 klasörünün bulunduğu Google hesabıyla** girin.
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU → Kaydet.**
3. **Çalışma zamanı → Tümünü çalıştır.** Drive izni istenince **İzin ver** deyin.
4. İlk seferde **Dosyaları seç** düğmesi çıkar: `faz4_r1_extra.zip` dosyasını seçin.
5. Birkaç dakika sonra `faz4_r1_derlemler.zip` kendiliğinden iner (üçüncü derlemler). Onu saklayın; CPU analizleri GPU koşularını beklemeden başlayabilir.
6. Bağlantı koparsa ya da GPU süresi biterse: defteri yeniden açıp yine **Tümünü çalıştır** deyin. Biten koşular atlanır; yarım kalan koşu son ara kayıttan (en çok ~20 dakika kayıpla) sürer.
7. Toplam GPU süresi tahminen **19–21 saat** (birkaç oturum). Sekme açık, bilgisayar uyanık kalmalı.
8. Hepsi bitince son hücre `faz4_r1_results.zip` dosyasını indirir. Bu dosyayı saklayın.

**Drive alanı:** ara kayıt dosyası XLM-R için yaklaşık 3,5 GB'dir (koşu bitince silinir). Drive'da en az **8 GB boş yer** olsun.

| Bölüm | İçerik | Koşu | Tahmini süre |
|---|---|---|---|
| B | 1 epoch tekrar: TRSAv1 ve winvoker-100 bin (nötr referans ters yön + negatif kontrol) | 12 | ~3 sa |
| D | Üçüncü derlemlerle nötr referans (Vitamins-Supplements, MüşteriYorumları; BERTurk, 3 tohum) | 6 | ~1 sa |
| C0 | winvoker tam eğitim, tohum 0 (bulaşma analizi) | 2 | ~2 sa |
| A | 3 epoch kontrolü: TRSAv1 ve winvoker-100 bin, her epoch sonunda değerlendirme | 12 | ~9–10 sa |
| C12 | winvoker tam eğitim, tohum 1 ve 2 | 4 | ~4 sa |

Süre tahminleri Faz 4 koşu sürelerinden hesaplandı; GPU'ya göre değişir.

Eski `faz4` klasörüne **hiçbir şey yazılmaz**; yeni çıktılar `faz4_r1` klasörüne gider."""

SETUP = """!pip -q install -U transformers accelerate
import torch
assert torch.cuda.is_available(), 'GPU yok: Çalışma zamanı türünü T4 GPU yapın.'
print('GPU:', torch.cuda.get_device_name(0))"""

DRIVE = """import os, shutil
from google.colab import drive
drive.mount('/content/drive')
SRC = '/content/drive/MyDrive/faz4'        # Faz 4 verisi ve özgün tahminler (yalnız okunur)
OUT = '/content/drive/MyDrive/faz4_r1'     # bu defterin çıktıları
DATA = OUT + '/data'; RUNDIR = OUT + '/runs'; CKDIR = OUT + '/ckpt'
for p in (DATA, RUNDIR, CKDIR): os.makedirs(p, exist_ok=True)
free = shutil.disk_usage('/content/drive/MyDrive').free / 1e9
print(f'Drive boş alan (Colab bildirimi): {free:.1f} GB')
if free < 8: print('UYARI: 8 GB altında. Ara kayıt yazılamayabilir; Drive ve çöp kutusunda yer açın.')"""

DATAC = r"""import hashlib, zipfile, glob
MD5 = __MD5__
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
def find(name):
    for d in (SRC + '/data', DATA):
        if os.path.exists(f'{d}/{name}'): return f'{d}/{name}'
    return None
need = [n for n in MD5 if find(n) is None]
if need:
    from google.colab import files
    print('Eksik dosyalar:', need)
    print('faz4_r1_extra.zip dosyasını seçin (faz4 verisi eksikse faz4_data_1.zip ve faz4_data_2.zip de).')
    for name in files.upload():
        zipfile.ZipFile(name).extractall(DATA)
PATHS = {}
for n, h in MD5.items():
    p = find(n); assert p, f'{n} bulunamadı'
    assert md5(p) == h, f'{n}: içerik beklenenden farklı ({p}). Eski ya da yanlış dosya.'
    PATHS[n[:-8]] = p
print(len(PATHS), 'veri dosyası doğrulandı.')"""

DEFS = r"""import json, time, re, unicodedata, platform, numpy as np, pandas as pd, torch, transformers
from sklearn.metrics import f1_score, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

MODELS = {'berturk': 'dbmdz/bert-base-turkish-cased', 'xlmr': 'FacebookAI/xlm-roberta-base'}
WINVOKER_TRAIN_CAP = 100_000
WINVOKER_VAL_N = 5_000          # %5; 100 bin alt örneklemin DIŞINDAKİ eğitim satırlarından
MAXLEN, BS, LR = 128, 32, 2e-5
CKPT_MIN = 20                   # ara kayıt aralığı (dakika)
dev = 'cuda'

_cache = {}
def load(name):
    if name not in _cache: _cache[name] = pd.read_parquet(PATHS[name])
    return _cache[name]

def normalize(t):               # auditkit/core.py ile aynı
    t = unicodedata.normalize('NFKC', str(t)).replace('İ', 'i').replace('I', 'ı').lower()
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', ' ', t)).strip()
_FOLD = str.maketrans('ıişğüöçâîû', 'iisguocaiu')
def fold(t): return normalize(t).translate(_FOLD)

def wf1(y, p, w, labels):
    cm = confusion_matrix(y, p, labels=labels, sample_weight=w).astype(float); f = []
    for i in range(len(labels)):
        tp = cm[i, i]; fp = cm[:, i].sum() - tp; fn = cm[i, :].sum() - tp
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))

def encode(tok, texts, chunk=20_000):     # parçalı: 440 bin satırda bellek taşmasın; sonuç tek seferde kodlamayla aynı
    texts = list(map(str, texts)); out = {'input_ids': [], 'attention_mask': []}
    for i in range(0, len(texts), chunk):
        e = tok(texts[i:i+chunk], truncation=True, max_length=MAXLEN, padding='max_length', return_tensors='np')
        for k in out: out[k].append(e[k].astype(np.int32))
    return {k: np.concatenate(v) for k, v in out.items()}

def autocast(): return torch.autocast(dev, dtype=torch.float16, enabled=(dev == 'cuda'))

@torch.no_grad()
def probs(model, tok, texts):
    model.eval(); out = []
    for i in range(0, len(texts), 256):
        e = tok(list(map(str, texts[i:i+256])), truncation=True, max_length=MAXLEN, padding=True, return_tensors='pt').to(dev)
        with autocast():
            lg = model(**e).logits
        out.append(lg.float().cpu().numpy())
    lg = np.concatenate(out)
    ex = np.exp(lg - lg.max(1, keepdims=True))
    return lg.argmax(1), ex / ex.sum(1, keepdims=True)

# Üçüncü derlemler (nötr referans). Eşleme ve temizlik kuralları sonuçlar görülmeden sabitlendi.
CORPORA = {'vitamin': 'turkish-nlp-suite/vitamins-supplements-reviews', 'musteri': 'turkish-nlp-suite/MusteriYorumlari'}
MUSTERI_STARS = {1: 12873, 2: 11472, 3: 18054, 4: 31207, 5: 30314}   # veri kartındaki yıldız sayıları
STAR2LABEL = {1: 'negative', 2: 'negative', 3: 'neutral', 4: 'positive', 5: 'positive'}

def fetch_corpus(name):
    '''Ham derlemi (text, star) Drive'a bir kez indirir; sürüm (commit) kaydedilir.'''
    p = f'{DATA}/third_{name}_raw.parquet'
    if os.path.exists(p): return pd.read_parquet(p)
    from datasets import load_dataset
    from huggingface_hub import HfApi
    repo = CORPORA[name]; sha = HfApi().dataset_info(repo).sha
    try:
        ds = load_dataset(repo, revision=sha)
    except Exception as e:      # betik tabanlı depo olursa HF'nin otomatik parquet dalı
        print(f'{name}: ana dal okunamadı ({type(e).__name__}); parquet dalı deneniyor')
        sha = 'refs/convert/parquet'; ds = load_dataset(repo, revision=sha)
    x = pd.concat([ds[k].to_pandas().assign(split=k) for k in ds], ignore_index=True)
    if name == 'vitamin':
        x['star'] = x.star.astype(int)
    else:                       # sınıf indeksi 0..4 -> 1..5 yıldız; kartla sayım denetimi
        x['star'] = x.label.astype(int) + 1
        got = x.star.value_counts().sort_index().to_dict()
        assert got == MUSTERI_STARS, f'Yıldız eşlemesi veri kartıyla uyuşmuyor: {got}'
    assert set(x.star) <= set(STAR2LABEL), set(x.star)
    x = x[['text', 'star', 'split']]
    x.to_parquet(p, index=False)
    jdump({'repo': repo, 'revision': sha, 'n': len(x), 'stars': {int(k): int(v) for k, v in x.star.value_counts().items()}},
          f'{DATA}/third_{name}_source.json')
    return x

def clean_corpus(name):
    '''Makalenin kendi ölçütü: çelişen etiketli ve kopya metinler çıkarılır; TRSAv1 ve winvoker ile ortak
    (>=4 kelime, ASCII'ye katlanmış anahtar) metinler çıkarılır ve payı raporlanır. Altın küme ve
    anotasyon öğeleriyle eşleşen metinler uzunluktan bağımsız çıkarılır.'''
    if name in _cache: return _cache[name]
    x = fetch_corpus(name).dropna(subset=['text']).reset_index(drop=True)
    x['label'] = x.star.map(STAR2LABEL)
    rep = {'n_raw': len(x)}
    x['k'] = x.text.map(fold); x = x[x.k != '']; rep['n_nonempty'] = len(x)
    x = x[x.groupby('k').label.transform('nunique') == 1]; rep['n_after_conflict'] = len(x)
    x = x.drop_duplicates('k').reset_index(drop=True); rep['n_after_dedup'] = len(x)
    long_ = x.text.map(lambda u: len(normalize(u).split()) >= 4)
    rep['n_ge4_words'] = int(long_.sum())
    drop = pd.Series(False, index=x.index)
    for other in ('TRSAv1_s0', 'winvoker_s0'):
        hit = long_ & x.k.isin(set(load(other).text.map(fold)))
        rep[f'overlap_ge4_{other[:-3]}'] = int(hit.sum()); rep[f'overlap_ge4_{other[:-3]}_pct'] = round(100 * hit.sum() / max(long_.sum(), 1), 3)
        drop |= hit
    ev = set()
    for other in ('annotation_items', 'gold_TRSAv1', 'gold_winvoker'):
        ev |= set(load(other).text.map(fold))
    hit = x.k.isin(ev) & ~drop; rep['removed_eval_match_other'] = int(hit.sum()); drop |= hit
    x = x[~drop].drop(columns=['k', 'split']).reset_index(drop=True)
    rep['n_final'] = len(x); rep['label_counts'] = {k: int(v) for k, v in x.label.value_counts().items()}
    jdump(rep, f'{RUNDIR}/third_{name}_report.json')
    print(name, rep)
    _cache[name] = x
    return x

def prepare(part, d, s):
    '''Eğitim, doğrulama ve değerlendirme kümeleri. e1 ve full: Faz 4 ile aynı eğitim kümesi kuralı.'''
    val = None
    if part == 'third':
        x = clean_corpus(d)
        te = x.groupby('label').sample(frac=0.2, random_state=s).sort_index(); rest = x.drop(te.index)
        k = min(rest.label.value_counts().min(), WINVOKER_TRAIN_CAP // 3)      # sınıf dengeli eğitim örneklemi
        tr = rest.groupby('label').sample(n=int(k), random_state=s)
        epochs = 3 if len(tr) <= 20000 else 1
        te = te.assign(clean=True)
    else:
        x = load('winvoker_s0' if d == 'winvoker' else f'{d}_s{s}')
        pool, te = x[x.part == 'train'], x[x.part == 'test']
        tr = pool
        if d == 'winvoker' and part in ('e1', 'e3'):
            tr = pool.groupby('label').sample(frac=WINVOKER_TRAIN_CAP / len(pool), random_state=s)
        epochs = 3 if part == 'e3' else 1
        if part == 'e3':
            if d == 'winvoker':
                rest = pool.drop(tr.index)
                val = rest.groupby('label').sample(frac=WINVOKER_VAL_N / len(rest), random_state=s)
            else:
                val = tr.groupby('label').sample(frac=0.05, random_state=s)
                tr = tr.drop(val.index)
            val = val[~val.text.isin(set(tr.text))]
    sets = {'test': te, 'gold_winvoker': load('gold_winvoker'), 'items': load('annotation_items')}
    if part == 'third':
        sets.update(gold_TRSAv1=load('gold_TRSAv1'), TRSAv1_all=load('TRSAv1_s0'))
    elif d == 'winvoker':
        sets.update(tmrd_all=load('TMRD_s0'), gold_TMRD=load('gold_TMRD'))
    else:
        sets.update(gold_TRSAv1=load('gold_TRSAv1'))
    return tr, val, te, sets, epochs

def evaluate(model, tok, labels, rdir, ep, val, te, sets, d):
    m = {'epoch': ep}
    if val is not None:
        _, P = probs(model, tok, val.text.tolist())
        yi = val.label.map({l: i for i, l in enumerate(labels)}).to_numpy()
        m['val_n'] = int(len(val)); m['val_loss'] = float(-np.log(np.clip(P[np.arange(len(yi)), yi], 1e-12, 1)).mean())
        m['val_acc'] = float((P.argmax(1) == yi).mean())
    for name, df in sets.items():
        am, P = probs(model, tok, df.text.tolist())
        pred = np.array(labels)[am]
        o = pd.DataFrame({'pred': pred})
        for i, l in enumerate(labels): o[f'p_{l}'] = P[:, i].astype('float32')
        o.to_parquet(f'{rdir}/ep{ep}_{name}.parquet', index=False)
        if name == 'test':
            c = df.clean.values.astype(bool)
            m['dirty_f1'] = float(f1_score(df.label, pred, average='macro')); m['dirty_acc'] = float((df.label.values == pred).mean())
            m['clean_f1'] = float(f1_score(df.label[c], pred[c], average='macro'))
        if name == f'gold_{d}':
            m['gold_f1'] = wf1(df.label, pred, df.weight, labels)
        if name == 'gold_TRSAv1':
            k = df.label.values == 'neutral'
            m['trsgold_neutral_hit'] = int((pred[k] == 'neutral').sum()); m['trsgold_neutral_n'] = int(k.sum())
        if name == 'TRSAv1_all':
            k = df.label.values == 'neutral'; m['trs_neutral_labelled_pred_neutral'] = float((pred[k] == 'neutral').mean())
        if name == 'gold_winvoker':
            k = df.label.values == 'neutral'
            m['wvgold_neutral_hit'] = int((pred[k] == 'neutral').sum()); m['wvgold_neutral_n'] = int(k.sum())
    return m

def jdump(obj, path):
    with open(path + '.tmp', 'w') as f: json.dump(obj, f, indent=1)
    os.replace(path + '.tmp', path)

def run(part, mname, d, s):
    tag = f'{part}_{mname}_{d}_s{s}'; rdir = f'{RUNDIR}/{tag}'; done = f'{rdir}/done.json'; ck = f'{CKDIR}/{tag}.pt'
    if os.path.exists(done): print(tag, 'zaten tamam, atlanıyor'); return
    os.makedirs(rdir, exist_ok=True); t0 = time.time()
    tr, val, te, sets, epochs = prepare(part, d, s)
    pd.DataFrame({'row': tr.index.to_numpy()}).to_parquet(f'{rdir}/train_rows.parquet', index=False)
    if val is not None: pd.DataFrame({'row': val.index.to_numpy()}).to_parquet(f'{rdir}/val_rows.parquet', index=False)
    labels = sorted(tr.label.unique()); l2i = {l: i for i, l in enumerate(labels)}
    y = tr.label.map(l2i).to_numpy(); n = len(y)
    tok = AutoTokenizer.from_pretrained(MODELS[mname])
    torch.manual_seed(s); np.random.seed(s)
    model = AutoModelForSequenceClassification.from_pretrained(MODELS[mname], num_labels=len(labels)).float().to(dev)
    enc = encode(tok, tr.text.tolist())
    spe = int(np.ceil(n / BS)); total = epochs * spe
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    scaler = torch.amp.GradScaler('cuda', enabled=(dev == 'cuda'))
    step, spent = 0, 0.0
    if os.path.exists(ck) and os.path.getsize(ck) > 0:
        try:
            c = torch.load(ck, map_location='cpu', weights_only=False)
            assert c['n'] == n and c['total'] == total
            model.load_state_dict(c['model']); opt.load_state_dict(c['opt']); sch.load_state_dict(c['sch']); scaler.load_state_dict(c['scaler'])
            torch.set_rng_state(c['rng']);
            if dev == 'cuda': torch.cuda.set_rng_state(c['cuda_rng'])
            step, spent = c['step'], c['spent']; del c
            print(f'{tag}: ara kayıttan sürüyor (adım {step}/{total})')
        except Exception as e:
            print(f'{tag}: ara kayıt okunamadı ({type(e).__name__}: {e}); koşu baştan başlıyor')
            torch.manual_seed(s); np.random.seed(s); step, spent = 0, 0.0
            model = AutoModelForSequenceClassification.from_pretrained(MODELS[mname], num_labels=len(labels)).float().to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
            sch = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
            scaler = torch.amp.GradScaler('cuda', enabled=(dev == 'cuda'))
    last = time.time()
    def save_ck():
        nonlocal last
        torch.save({'n': n, 'total': total, 'step': step, 'spent': spent + time.time() - t0, 'model': model.state_dict(),
                    'opt': opt.state_dict(), 'sch': sch.state_dict(), 'scaler': scaler.state_dict(), 'rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state() if dev == 'cuda' else None}, ck)
        last = time.time(); print(f'  ara kayıt: adım {step}/{total}')
    print(f'{tag}: eğitim {n} satır, {epochs} epoch, {total} adım' + ('' if val is None else f', doğrulama {len(val)}'))
    for ep in range(1, epochs + 1):
        end = ep * spe
        if step < end:
            idx = np.arange(n); np.random.default_rng(s * 100 + ep - 1).shuffle(idx)
            model.train()
            while step < end:
                b = step - (ep - 1) * spe; j = idx[b * BS:(b + 1) * BS]
                xb = {k: torch.tensor(v[j], dtype=torch.long).to(dev) for k, v in enc.items()}; yb = torch.tensor(y[j]).to(dev)
                with autocast():
                    loss = model(**xb, labels=yb).loss
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
                model.train(); step += 1
                if step % 500 == 0: print(f'  adım {step}/{total}, kayıp {loss.item():.3f}, {(time.time()-t0)/60:.1f} dk')
                if time.time() - last > CKPT_MIN * 60 and step < end: save_ck()
        ej = f'{rdir}/ep{ep}.json'
        if not os.path.exists(ej):
            if epochs > 1 or total > 5000: save_ck()
            m = evaluate(model, tok, labels, rdir, ep, val, te, sets, d)
            jdump(m, ej)
            print(f'  epoch {ep}: ' + ', '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}' for k, v in m.items() if k != 'epoch'))
    jdump({'tag': tag, 'part': part, 'model': mname, 'dataset': d, 'seed': s, 'n_train': int(n), 'epochs': epochs, 'labels': labels,
           'minutes': round((spent + time.time() - t0) / 60, 1), 'torch': torch.__version__, 'transformers': transformers.__version__,
           'pandas': pd.__version__, 'python': platform.python_version(),
           'gpu': torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu'}, done)
    if os.path.exists(ck):
        open(ck, 'wb').close(); os.remove(ck)      # önce boşalt: Drive çöpünde yer kaplamasın
    print(f'{tag} tamam — {(spent + time.time() - t0)/60:.1f} dk')
    del model, opt, enc
    if dev == 'cuda': torch.cuda.empty_cache()"""

FETCH = r"""# Üçüncü derlemler Hugging Face'ten indirilir (GPU kullanmaz) ve ayrı bir zip olarak bilgisayarınıza gelir.
import zipfile
for name in CORPORA:
    try:
        x = fetch_corpus(name); print(name, len(x), 'satır, yıldız dağılımı:', x.star.value_counts().sort_index().to_dict())
    except Exception as e:
        print(f'{name} indirilemedi: {type(e).__name__}: {e}')
parts = glob.glob(f'{DATA}/third_*')
if parts and not os.path.exists(f'{OUT}/faz4_r1_derlemler.zip'):
    with zipfile.ZipFile('/content/faz4_r1_derlemler.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in parts: z.write(p, os.path.basename(p))
    if len(parts) == 2 * len(CORPORA):
        shutil.copy('/content/faz4_r1_derlemler.zip', f'{OUT}/faz4_r1_derlemler.zip')
    from google.colab import files; files.download('/content/faz4_r1_derlemler.zip')"""

QUEUE = r"""# Gerekirse bir oturumda yalnız bir bölümü ya da veri setini çalıştırın, ör. PARCALAR = ['B']  /  VERI = ['TRSAv1']
PARCALAR = ['B', 'D', 'C0', 'A', 'C12']
VERI = ['TRSAv1', 'winvoker']

def queue(p):
    if p == 'B':   return [('e1', m, d, s) for s in (0, 1, 2) for d in ('TRSAv1', 'winvoker') for m in MODELS]
    if p == 'C0':  return [('full', m, 'winvoker', 0) for m in MODELS]
    if p == 'A':   return [('e3', m, d, s) for s in (0, 1, 2) for d in ('TRSAv1', 'winvoker') for m in MODELS]
    if p == 'C12': return [('full', m, 'winvoker', s) for s in (1, 2) for m in MODELS]
    if p == 'D':
        ok = [n for n in CORPORA if os.path.exists(f'{DATA}/third_{n}_raw.parquet')]
        if len(ok) < len(CORPORA): print('UYARI: indirilemeyen derlem atlanıyor:', sorted(set(CORPORA) - set(ok)))
        return [('third', 'berturk', n, s) for n in ok for s in (0, 1, 2)]
    raise ValueError(p)

for p in PARCALAR:
    q = [r for r in queue(p) if r[2] in VERI or r[0] == 'third']
    print(f'===== Bölüm {p}: {len(q)} koşu =====')
    for r in q: run(*r)
print('Seçilen kuyruk bitti.')"""

SUMMARY = r"""# Özet tablolar (o ana kadar biten koşularla; istediğiniz zaman çalıştırılabilir)
def J(p): return json.load(open(p))
runs = [J(p) for p in glob.glob(f'{RUNDIR}/*/done.json')]
E, rep, cont, seen_faz4 = [], [], [], set()
for r in runs:
    rd = f"{RUNDIR}/{r['tag']}"
    for ep in range(1, r['epochs'] + 1):
        E.append({**{k: r[k] for k in ('part', 'model', 'dataset', 'seed')}, **J(f'{rd}/ep{ep}.json')})
    d, m, s = r['dataset'], r['model'], r['seed']
    op = f'{SRC}/runs/pred_{m}_{d}_s{s}.parquet'
    if r['part'] in ('e1', 'e3') and os.path.exists(op):
        _, _, te, _, _ = prepare('e1', d, s)
        old = pd.read_parquet(op).pred.values
        if r['part'] == 'e1':
            new = pd.read_parquet(f'{rd}/ep1_test.parquet').pred.values
            rep.append(dict(model=m, dataset=d, seed=s, agreement=(old == new).mean(),
                            f1_faz4=f1_score(te.label, old, average='macro'), f1_tekrar=f1_score(te.label, new, average='macro')))
        if (m, d, s) not in seen_faz4:      # özgün Faz 4 skorları her koşul için bir kez
            seen_faz4.add((m, d, s))
            og = pd.read_parquet(f'{SRC}/runs/predgold_{m}_{d}_s{s}.parquet').pred.values
            g = load(f'gold_{d}'); c = te.clean.values.astype(bool)
            E.append(dict(part='faz4', model=m, dataset=d, seed=s, epoch=1, dirty_f1=f1_score(te.label, old, average='macro'),
                          clean_f1=f1_score(te.label[c], old[c], average='macro'), gold_f1=wf1(g.label, og, g.weight, sorted(te.label.unique()))))
if rep:
    R = pd.DataFrame(rep); print('\n1) 1 epoch tekrar, Faz 4 özgün tahminleriyle karşılaştırma')
    print(R.sort_values(['dataset', 'model', 'seed']).round(4).to_string(index=False))
    if (abs(R.f1_faz4 - R.f1_tekrar) > 0.005).any(): print('DİKKAT: bazı koşularda makro-F1 farkı 0,005 üstünde.')
if E:
    T = pd.DataFrame(E)
    cols = [c for c in ('dirty_f1', 'clean_f1', 'gold_f1', 'val_loss', 'wvgold_neutral_hit', 'trsgold_neutral_hit', 'trs_neutral_labelled_pred_neutral') if c in T]
    G = T.groupby(['dataset', 'model', 'part', 'epoch'])[cols].mean()
    G['tohum_sayisi'] = T.groupby(['dataset', 'model', 'part', 'epoch']).size()
    print('\n2) Tohum ortalamaları (faz4 = özgün 1 epoch; e1 = tekrar; e3 = 3 epoch; full = tam winvoker)')
    print(G.round(4).to_string())
    G.reset_index().to_csv(f'{RUNDIR}/ozet.csv', index=False)

tm = load('TMRD_s0'); wv = load('winvoker_s0'); pool = wv[wv.part == 'train']
if any(r['dataset'] == 'winvoker' for r in runs):
    wk = pool.text.map(fold); wkset = set(wk)
    t = tm.assign(k=tm.text.map(fold)); t['nw'] = t.text.map(lambda u: len(normalize(u).split()))
    t['overlap'] = t.k.isin(wkset) & (t.nw >= 4); test = (t.part == 'test').values
    for r in runs:
        if r['dataset'] != 'winvoker': continue
        rd = f"{RUNDIR}/{r['tag']}"
        rows = pd.read_parquet(f'{rd}/train_rows.parquet').row.values
        seen = t.k.isin(set(wk.loc[rows])).values
        p = pd.read_parquet(f"{rd}/ep{r['epochs']}_tmrd_all.parquet").pred.values
        ok = (p == t.label.values); nn = (p != 'neutral')
        for grp, k in (('örtüşen, eğitimde', t.overlap.values & seen), ('örtüşen, eğitimde değil', t.overlap.values & ~seen), ('örtüşmeyen', ~t.overlap.values)):
            k = k & test; kk = k & nn
            cont.append(dict(part=r['part'], model=r['model'], seed=r['seed'], grup=grp, n=int(k.sum()),
                             dogruluk=ok[kk].mean() if kk.sum() else np.nan, notr_dislanan=int((k & ~nn).sum())))
    C = pd.DataFrame(cont)
    print('\n3) TMRD testi (s0): winvoker modelleri; doğruluk nötr tahminler dışlanarak')
    print(C.groupby(['part', 'model', 'grup'])[['n', 'dogruluk', 'notr_dislanan']].mean().round(4).to_string())
    C.to_csv(f'{RUNDIR}/ozet_bulasma.csv', index=False)"""

ZIP = r"""# Sonuç paketi. Yarım durumda da çalıştırılabilir (yalnız o ana kadarkiler paketlenir).
n_done = len(glob.glob(f'{RUNDIR}/*/done.json'))
shutil.make_archive('/content/faz4_r1_results', 'zip', RUNDIR)
shutil.copy('/content/faz4_r1_results.zip', f'{OUT}/faz4_r1_results.zip')
print(n_done, 'tamamlanmış koşu paketlendi. Kopyası Drive: faz4_r1/faz4_r1_results.zip')
from google.colab import files; files.download('/content/faz4_r1_results.zip')"""


def build(md5s):
    def code(src): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(True)}
    datac = DATAC.replace("__MD5__", "{\n" + "".join(f"    {k!r}: {v!r},\n" for k, v in md5s.items()) + "}")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": INTRO.splitlines(True)}] + \
            [code(c) for c in (SETUP, DRIVE, datac, DEFS, FETCH, QUEUE, SUMMARY, ZIP)]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "nbformat": 4, "nbformat_minor": 0}


MD5S = {
    'TRSAv1_s0.parquet': '8d89f9688863b53b387a54a217b4053d',
    'TRSAv1_s1.parquet': '42b7c2c1f01729475bb7ac570f9ad591',
    'TRSAv1_s2.parquet': 'd7d4bb429bdc9ea2f69cb15ec8b2a9b6',
    'winvoker_s0.parquet': '8f42367ffb5ecb6e895509cb26cf182a',
    'TMRD_s0.parquet': '665e59bfb14abdd69d23d1743173f0f0',
    'gold_TRSAv1.parquet': '9bd5699d9fda0ed67096ac31187852fb',
    'gold_winvoker.parquet': '3872a53ebe260df46c58e161bda731d2',
    'gold_TMRD.parquet': '91d29d751ecce9cd7de628a5367c2e2d',
    'annotation_items.parquet': '806c5d1dbfa9f9752fab4c8b1ee62d11',
}

if __name__ == "__main__":
    json.dump(build(MD5S), open(sys.argv[1] if len(sys.argv) > 1 else "Faz4_R1.ipynb", "w"), ensure_ascii=False, indent=1)
    print("ok")
