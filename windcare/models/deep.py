"""Approches avancees (PyTorch) : autoencodeur multivarie et LSTM temporel.

* AutoencoderNBM : reconstruit l'ensemble des capteurs retenus a travers un goulot
  d'etranglement ; l'erreur de reconstruction mesure l'ecart a la structure normale des
  correlations entre capteurs. Fonctionne aussi en mode "blind" (capteurs anonymes).
* LSTMNBM : predit les temperatures surveillees a partir des 4 dernieres heures du contexte
  (vent, puissance, vitesse...). Le reseau ne voit jamais l'historique de la cible, il ne peut
  donc pas "suivre" une derive lente : il doit expliquer la cible par la dynamique d'exploitation.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

from windcare.models.base import NormalBehaviorModel


def _train_loop(model: nn.Module, make_batches, val_fn, epochs: int, lr: float, patience: int) -> list[float]:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, bad, history = np.inf, None, 0, []
    for _ in range(epochs):
        model.train()
        for xb, yb in make_batches():
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(val_fn())
        history.append(v)
        if v < best - 1e-4:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return history


# ---------------------------------------------------------------------- autoencodeur
class _AE(nn.Module):
    def __init__(self, d: int, hidden: list[int], code: int):
        super().__init__()
        enc, last = [], d
        for h in hidden:
            enc += [nn.Linear(last, h), nn.ReLU()]
            last = h
        enc.append(nn.Linear(last, code))
        dec, last = [], code
        for h in reversed(hidden):
            dec += [nn.Linear(last, h), nn.ReLU()]
            last = h
        dec.append(nn.Linear(last, d))
        self.encoder, self.decoder = nn.Sequential(*enc), nn.Sequential(*dec)

    def forward(self, x):
        return self.decoder(self.encoder(x))


class AutoencoderNBM(NormalBehaviorModel):
    name = "autoencoder"
    needs_domain = False

    def fit(self, X, pre, fit_mask, val_mask):
        torch.manual_seed(self.seed)
        p = self.params
        self.monitored = list(pre.spec.features)
        Xf = torch.from_numpy(X.loc[fit_mask, self.monitored].to_numpy(np.float32))
        Xv = torch.from_numpy(X.loc[val_mask, self.monitored].to_numpy(np.float32))
        code = min(p["code"], max(2, len(self.monitored) // 3))
        self.net = _AE(len(self.monitored), p["hidden"], code)
        gen = torch.Generator().manual_seed(self.seed)

        def batches():
            perm = torch.randperm(len(Xf), generator=gen)
            for i in range(0, len(Xf), p["batch_size"]):
                xb = Xf[perm[i:i + p["batch_size"]]]
                yield xb + p["noise"] * torch.randn_like(xb), xb

        self.history = _train_loop(self.net, batches, lambda: nn.functional.mse_loss(self.net(Xv), Xv),
                                   p["epochs"], p["lr"], p["patience"])

    def residuals(self, X, pre):
        x = torch.from_numpy(X[self.monitored].to_numpy(np.float32))
        with torch.no_grad():
            rec = torch.cat([self.net(x[i:i + 8192]) for i in range(0, len(x), 8192)]).numpy()
        return pd.DataFrame(x.numpy() - rec, index=X.index, columns=self.monitored)


# ---------------------------------------------------------------------- LSTM
class _LSTMReg(nn.Module):
    def __init__(self, d_in: int, hidden: int, d_out: int):
        super().__init__()
        self.lstm = nn.LSTM(d_in, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + d_in, hidden), nn.ReLU(), nn.Linear(hidden, d_out))

    def forward(self, x):                      # x : (batch, window, d_in)
        h, _ = self.lstm(x)
        return self.head(torch.cat([h[:, -1], x[:, -1]], dim=1))


class LSTMNBM(NormalBehaviorModel):
    name = "lstm"
    needs_domain = True

    def _windows(self, X, pre) -> torch.Tensor:
        """Fenetres glissantes (vue sans copie) : ligne t -> contexte des `window` derniers pas."""
        w = self.params["window"]
        C = X[pre.spec.context].to_numpy(np.float32)
        C = np.concatenate([np.repeat(C[:1], w - 1, axis=0), C])
        return torch.from_numpy(C).unfold(0, w, 1).permute(0, 2, 1)   # (T, window, d_in)

    def fit(self, X, pre, fit_mask, val_mask):
        torch.manual_seed(self.seed)
        p = self.params
        self.monitored = list(pre.spec.targets)
        W = self._windows(X, pre)
        Y = torch.from_numpy(X[self.monitored].to_numpy(np.float32))
        fit_idx, val_idx = np.flatnonzero(fit_mask), np.flatnonzero(val_mask)
        rng = np.random.default_rng(self.seed)
        if len(val_idx) > 8000:
            val_idx = np.sort(rng.choice(val_idx, 8000, replace=False))
        self.net = _LSTMReg(W.shape[2], p["hidden"], len(self.monitored))
        Wv, Yv = W[val_idx].contiguous(), Y[val_idx]

        def batches():
            idx = rng.choice(fit_idx, min(len(fit_idx), p["max_train_windows"]), replace=False)
            for i in range(0, len(idx), p["batch_size"]):
                b = torch.from_numpy(idx[i:i + p["batch_size"]])
                yield W[b].contiguous(), Y[b]

        self.history = _train_loop(self.net, batches, lambda: nn.functional.mse_loss(self.net(Wv), Yv),
                                   p["epochs"], p["lr"], p["patience"])

    def residuals(self, X, pre):
        W = self._windows(X, pre)
        with torch.no_grad():
            pred = torch.cat([self.net(W[i:i + 4096].contiguous()) for i in range(0, len(W), 4096)]).numpy()
        return pd.DataFrame(X[self.monitored].to_numpy() - pred, index=X.index, columns=self.monitored)
