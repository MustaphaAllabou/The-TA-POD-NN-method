"""
Neural networks (Section 3.7 of the paper).

MLP        multilayer perceptron with SiLU activations, trained with Adam
           (learning rate decaying from lr to lr / 100 along a cosine), mini-batches,
           mean-squared error; keeps the weights of its best validation loss
           (checked every 10 epochs).

Regressor  an MLP with its input and output scalings:
               inputs  (t, time_scale, Q_max) -> mapped to [-1, 1] (min / max of the training set)
               outputs Y -> (Y - shift) / scale
           Coefficients a or b: shift = 0, scale = std of the first coefficient
           (one scalar, so that the loss stays proportional to the error on the field).
           Front position:      shift = mean, scale = std of the training fronts.

PyTorch is imported only inside the functions, so the rest of the package works without it.
"""
import time

import numpy as np


class MLP:
    """Multilayer perceptron (width neurons x depth hidden layers)."""

    def __init__(self, width=128, depth=4, epochs=2000, learning_rate=1e-3, batch_size=256,
                 seed=0, device="cpu"):
        self.width, self.depth = width, depth
        self.epochs, self.learning_rate, self.batch_size = epochs, learning_rate, batch_size
        self.seed, self.device = seed, device

    def _build(self, n_in, n_out):
        import torch.nn as nn
        layers, d = [], n_in
        for _ in range(self.depth):
            layers += [nn.Linear(d, self.width), nn.SiLU()]
            d = self.width
        layers.append(nn.Linear(d, n_out))
        return nn.Sequential(*layers)

    def fit(self, X, Y, X_val, Y_val, name=""):
        """Train on (X, Y); keep the weights with the lowest loss on (X_val, Y_val)."""
        import torch
        start = time.time()
        torch.manual_seed(self.seed)
        device = torch.device(self.device)
        self.n_in, self.n_out = X.shape[1], Y.shape[1]
        self.net = self._build(self.n_in, self.n_out).to(device)
        optimiser = torch.optim.Adam(self.net.parameters(), lr=self.learning_rate)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=self.epochs, eta_min=1e-2 * self.learning_rate)
        tensor = lambda A: torch.as_tensor(np.asarray(A, np.float32), device=device)
        Xt, Yt, Xv, Yv = tensor(X), tensor(Y), tensor(X_val), tensor(Y_val)
        generator = torch.Generator().manual_seed(self.seed)

        best, best_state = np.inf, None
        # history of the losses (read only: the training is unchanged)
        self.history = dict(epoch=[], train=[], val_epoch=[], val=[])
        for epoch in range(self.epochs):
            self.net.train()
            order = torch.randperm(len(Xt), generator=generator).to(device)
            total = 0.0
            for i in range(0, len(Xt), self.batch_size):
                batch = order[i:i + self.batch_size]
                loss = ((self.net(Xt[batch]) - Yt[batch]) ** 2).mean()
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                total += loss.item() * len(batch)
            schedule.step()
            self.history["epoch"].append(epoch)
            self.history["train"].append(total / len(Xt))      # mean over the epoch
            if epoch % 10 == 0 or epoch == self.epochs - 1:        # validation
                self.net.eval()
                with torch.no_grad():
                    val_loss = ((self.net(Xv) - Yv) ** 2).mean().item()
                self.history["val_epoch"].append(epoch)
                self.history["val"].append(val_loss)
                if val_loss < best:
                    best = val_loss
                    best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(best_state)
        self.net.eval()
        self.best_val_loss = best
        print(f"      network {name:18s}: {len(X)} training snapshots, best validation loss "
              f"{best:.2e} ({(time.time() - start) / 60:.1f} min)")
        return self

    def predict(self, X):
        import torch
        with torch.no_grad():
            Y = self.net(torch.as_tensor(np.asarray(X, np.float32), device=torch.device(self.device)))
        return Y.cpu().numpy().astype(np.float64)

    def save(self, path, **extra):
        import torch
        settings = dict(width=self.width, depth=self.depth, epochs=self.epochs,
                        learning_rate=self.learning_rate, batch_size=self.batch_size, seed=self.seed)
        torch.save(dict(state=self.net.state_dict(), n_in=self.n_in, n_out=self.n_out,
                        settings=settings, extra=extra, history=getattr(self, "history", None)),
                   path)

    @classmethod
    def load(cls, path, device="cpu"):
        """Returns (network, extra information saved with it)."""
        import torch
        data = torch.load(path, map_location=device, weights_only=False)
        mlp = cls(**data["settings"], device=device)
        mlp.n_in, mlp.n_out = data["n_in"], data["n_out"]
        mlp.net = mlp._build(mlp.n_in, mlp.n_out).to(device)
        mlp.net.load_state_dict(data["state"])
        mlp.net.eval()
        mlp.history = data.get("history")                 # None for older files
        return mlp, data["extra"]


class Regressor:
    """Inputs X (n, 3) -> outputs Y (n, m), with the scalings described above."""

    def fit(self, X, Y, X_val, Y_val, settings, centre=False, name=""):
        """centre=False: coefficients (shift 0, one scale); centre=True: front (mean, std)."""
        self.low, self.high = X.min(axis=0), X.max(axis=0)
        if centre:
            self.shift, self.scale = Y.mean(), Y.std()
        else:
            self.shift, self.scale = 0.0, Y[:, 0].std()
        self.mlp = MLP(**settings).fit(self.inputs(X), (Y - self.shift) / self.scale,
                                       self.inputs(X_val), (Y_val - self.shift) / self.scale, name=name)
        return self

    def inputs(self, X):
        """Each input mapped to [-1, 1]."""
        return 2.0 * (X - self.low) / (self.high - self.low) - 1.0

    def predict(self, X):
        return self.mlp.predict(self.inputs(X)) * self.scale + self.shift

    def save(self, path, **extra):
        self.mlp.save(path, low=self.low, high=self.high, shift=self.shift, scale=self.scale, **extra)

    @classmethod
    def load(cls, path, device="cpu"):
        reg = cls()
        reg.mlp, extra = MLP.load(path, device)
        reg.low, reg.high = np.asarray(extra["low"]), np.asarray(extra["high"])
        reg.shift, reg.scale = extra["shift"], extra["scale"]
        return reg
