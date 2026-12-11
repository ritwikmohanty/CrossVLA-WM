from typing import Literal

import torch
from torch import Tensor, nn

Mode = Literal["none", "token", "film"]


class Conditioner(nn.Module):
    """Tells the model which robot it is controlling. Adding a robot adds one embedding row, nothing else.

    none:  no parameters; masks and normalization carry all robot information.
    token: the robot's embedding becomes one extra input token for the backbone.
    film:  the embedding produces (gamma, beta) for every action-head block, zero-initialised so
           training starts exactly like `none`.
    """

    def __init__(self, mode: Mode, num_robots: int, d_emb: int = 128, d_lm: int | None = None, film_dims: list[int] = ()):
        super().__init__()
        self.mode = mode
        if mode == "none":
            return
        self.table = nn.Embedding(num_robots, d_emb)
        if mode == "token":
            self.to_token = nn.Linear(d_emb, d_lm)
        if mode == "film":
            self.to_film = nn.ModuleList(nn.Linear(d_emb, 2 * d) for d in film_dims)
            for layer in self.to_film:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def embedding(self, robot_id: Tensor) -> Tensor | None:
        return None if self.mode == "none" else self.table(robot_id)

    def token(self, robot_id: Tensor) -> Tensor | None:
        return self.to_token(self.table(robot_id)).unsqueeze(1) if self.mode == "token" else None

    def film(self, robot_id: Tensor) -> list[tuple[Tensor, Tensor]] | None:
        if self.mode != "film":
            return None
        e = self.table(robot_id)
        return [tuple(layer(e).chunk(2, dim=-1)) for layer in self.to_film]
