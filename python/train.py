"""train.py — VLA（画像＋指示文 → 舵角・目標速度）の学習と書き出し。cpp/policy.hpp と同じ形。
  python train.py out_policy.bin texts.tsv data_prefix... [--epochs N] [--init old.bin]
  python train.py out_policy.bin texts.tsv data_prefix... --siglip temb.bin [--init-vision ngram_policy.bin]
      言葉側を SigLIP 2 の文ベクトル（temb.bin、texts.tsv の行の順に 768 次元）にした版（重みの版 2）
  python train.py parity policy.bin texts.tsv data_prefix n [temb.bin]     C++ の vla_tool infer と比べる用に出力を表示
"""
import sys, struct, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

H, W, VOCAB, EMB, TXT, HID, HID2, NI, SIG = 64, 128, 2048, 32, 64, 128, 64, 5, 768

class DrivePolicy(nn.Module):
    def __init__(s, sig=False):
        super().__init__()
        s.sig = sig
        s.c1 = nn.Conv2d(3, 24, 5, 2, 2); s.c2 = nn.Conv2d(24, 32, 3, 2, 1)
        s.c3 = nn.Conv2d(32, 48, 3, 2, 1); s.c4 = nn.Conv2d(48, 64, 3, 1, 1)
        s.fc1 = nn.Linear(64 * (H // 8) * (W // 8), HID)
        if not sig: s.emb = nn.Parameter(torch.randn(VOCAB, EMB) * 0.3)
        s.t1 = nn.Linear(SIG if sig else EMB, TXT); s.gam = nn.Linear(TXT, HID); s.bet = nn.Linear(TXT, HID); s.cls = nn.Linear(TXT, NI)
        s.fc2 = nn.Linear(HID + 1, HID2); s.out = nn.Linear(HID2, 2)
        for m in (s.gam, s.bet): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def text(s, tok, mask):  # tok: [T, L] long, mask: [T, L] float
        e = (s.emb[tok] * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        t = F.relu(s.t1(e))
        return s.gam(t), s.bet(t), s.cls(t)

    def text_vec(s, v):  # v: [T, 768]（SigLIP 版）
        t = F.relu(s.t1(v))
        return s.gam(t), s.bet(t), s.cls(t)

    def forward(s, img, speed, g, b):  # img: [B,3,H,W] float (-0.5..0.5)
        x = F.relu(s.c1(img)); x = F.relu(s.c2(x)); x = F.relu(s.c3(x)); x = F.relu(s.c4(x))
        h = F.relu(s.fc1(x.flatten(1)))
        h = h * (1 + g) + b
        h = torch.cat([h, speed[:, None] / 20], 1)
        return s.out(F.relu(s.fc2(h)))

    def tensors(s):
        out = []
        for c in (s.c1, s.c2, s.c3, s.c4): out += [c.weight, c.bias]
        out += [s.fc1.weight, s.fc1.bias] + ([] if s.sig else [s.emb])
        for l in (s.t1, s.gam, s.bet, s.cls, s.fc2, s.out): out += [l.weight, l.bias]
        return out

def save(m, path):
    a = np.concatenate([t.detach().cpu().float().numpy().ravel() for t in m.tensors()]).astype("<f4")
    with open(path, "wb") as f: f.write(b"VLAD" + struct.pack("<II", 2 if m.sig else 1, a.size) + a.tobytes())

def version(path): return struct.unpack("<I", open(path, "rb").read(8)[4:8])[0]

def load(m, path):
    d = open(path, "rb").read(); assert d[:4] == b"VLAD"
    n = struct.unpack("<I", d[8:12])[0]; a = np.frombuffer(d[12:12 + 4 * n], "<f4"); o = 0
    with torch.no_grad():
        for t in m.tensors(): k = t.numel(); t.copy_(torch.from_numpy(a[o:o + k].copy()).view_as(t)); o += k
    assert o == n

def load_texts(path):
    rows = [l.rstrip("\n").split("\t") for l in open(path, encoding="utf-8") if l.strip()]
    intent = np.array([int(r[0]) for r in rows]); test = np.array([int(r[1]) for r in rows])
    ids = [[int(x) for x in r[3].split()] for r in rows]; L = max(map(len, ids))
    tok = np.zeros((len(ids), L), np.int64); mask = np.zeros((len(ids), L), np.float32)
    for i, v in enumerate(ids): tok[i, :len(v)] = v; mask[i, :len(v)] = 1
    return intent, test, [r[2] for r in rows], torch.from_numpy(tok), torch.from_numpy(mask)

def load_data(prefixes):
    imgs, metas = [], []
    # data/d0_* のように .img と .meta の両方が渡っても 1 つにまとめる
    prefixes = list(dict.fromkeys(p[:-5] if p.endswith(".meta") else p[:-4] if p.endswith(".img") else p for p in prefixes))
    for p in prefixes:
        m = np.fromfile(p + ".meta", "<f4").reshape(-1, 6)
        imgs.append(np.fromfile(p + ".img", np.uint8).reshape(-1, H, W, 3)[:len(m)]); metas.append(m)
    return np.concatenate(imgs), np.concatenate(metas)

def to_img(u8):  # [B,H,W,3] uint8 -> [B,3,H,W]
    return u8.permute(0, 3, 1, 2).float() / 255 - 0.5

def main():
    if sys.argv[1] == "parity":
        pol, tex, pre, n = sys.argv[2:6]
        m = DrivePolicy(version(pol) == 2); load(m, pol); _, _, _, tok, mask = load_texts(tex)
        img, meta = load_data([pre]); n = int(n)
        with torch.no_grad():
            ti = torch.from_numpy(meta[:n, 4].astype(np.int64))
            if m.sig:
                temb = torch.from_numpy(np.fromfile(sys.argv[6], "<f4").reshape(-1, SIG))
                g, b, _ = m.text_vec(temb[ti])
            else: g, b, _ = m.text(tok[ti], mask[ti])
            o = m(to_img(torch.from_numpy(img[:n])), torch.from_numpy(meta[:n, 0]), g, b)
        for r in o.numpy(): print("%.6f %.6f" % (r[0] * 0.5, r[1] * 20))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("texts"); ap.add_argument("data", nargs="+")
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--init"); ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--siglip"); ap.add_argument("--init-vision")
    ap.add_argument("--bs", type=int, default=256); ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(0); np.random.seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    intent, test, _, tok, mask = load_texts(a.texts)
    tok, mask = tok.to(dev), mask.to(dev)
    img, meta = load_data(a.data)
    N = len(meta); print("samples", N, "device", dev, flush=True)
    img_t = torch.from_numpy(img).to(dev); meta_t = torch.from_numpy(meta).to(dev)
    sig = a.siglip is not None
    m = DrivePolicy(sig)
    if a.init: load(m, a.init)
    if a.init_vision:  # n-gram 版の目（と FiLM 以降）をそのまま借りて始める。言葉の入口だけ新しい
        src = DrivePolicy(version(a.init_vision) == 2); load(src, a.init_vision)
        sd = {k: v for k, v in src.state_dict().items() if not k.startswith(("emb", "t1."))}
        print("init-vision:", m.load_state_dict(sd, strict=False))
    if sig: temb = torch.from_numpy(np.fromfile(a.siglip, "<f4").reshape(-1, SIG)).to(dev); assert len(temb) == len(intent)
    m.to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (N // a.bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    # 意図ごとの「学習用の言い回し」の表（足りない分は繰り返して同じ長さに）
    train_txt = np.where(test == 0)[0]
    by_intent = [train_txt[intent[train_txt] == k] for k in range(NI)]
    K = max(map(len, by_intent))
    table = torch.tensor(np.stack([np.resize(v, K) for v in by_intent]), device=dev)
    t0 = time.time()
    for ep in range(a.epochs):
        perm = torch.randperm(N, device=dev); tot = torch.zeros(3, device=dev); nb = 0
        for i in range(0, N - a.bs + 1, a.bs):
            idx = perm[i:i + a.bs]; mb = meta_t[idx]; B = len(idx)
            x = to_img(img_t[idx])
            # 明るさ・色の小さなゆらぎ
            x = x * (1 + 0.1 * torch.randn(B, 1, 1, 1, device=dev)) + 0.04 * torch.randn(B, 3, 1, 1, device=dev)
            # 指示文はその意図の「学習用の言い回し」からランダムに引き直す（言い回しに依存させない）
            it = mb[:, 3].long()
            ti = table[it, torch.randint(0, K, (B,), device=dev)]
            if sig:  # 文ベクトルに小さなゆらぎと dropout
                tv = temb[ti]
                tv = F.dropout(tv + 0.005 * torch.randn_like(tv), 0.1)
                g, b, logit = m.text_vec(tv)
            else:
                # 文字 n-gram の 2 割をランダムに落とす（最低 1 つは残す）
                mk = mask[ti] * (torch.rand(mask[ti].shape, device=dev) > 0.2).float()
                mk[:, 0] = torch.maximum(mk[:, 0], (mk.sum(1) == 0).float())
                g, b, logit = m.text(tok[ti], mk)
            o = m(x, mb[:, 0], g, b)
            ls = F.smooth_l1_loss(o[:, 0], mb[:, 1] / 0.5, beta=0.05) * 4
            lv = F.smooth_l1_loss(o[:, 1], mb[:, 2] / 20, beta=0.05)
            lc = F.cross_entropy(logit, it)
            loss = ls + lv + 0.1 * lc
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += torch.stack([ls.detach(), lv.detach(), lc.detach()]); nb += 1
        tot = (tot / nb).tolist()
        print("epoch %d  steer %.4f  speed %.4f  cls %.4f  (%.0f s)" % (ep, tot[0], tot[1], tot[2], time.time() - t0), flush=True)
        m.cpu(); save(m, a.out); m.to(dev)
    print("saved", a.out)

if __name__ == "__main__":
    main()
