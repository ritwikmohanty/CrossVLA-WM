import torch
from torch import Tensor, nn

from crossvla.data.vision import SMOLVLM2
from crossvla.embodiment.slots import CAMERA_SLOTS, K


class ContextEncoder(nn.Module):
    """Builds the input sequence [camera tokens | instruction | state | optional robot token] and runs a
    language model over it. Subclasses supply the language model; this class owns the sequence layout."""

    def __init__(self, d_model: int, d_img: int):
        super().__init__()
        self.d_model = d_model
        self.img_proj = nn.Identity() if d_img == d_model else nn.Linear(d_img, d_model)
        self.camera_emb = nn.Parameter(torch.zeros(len(CAMERA_SLOTS), d_model))
        self.absent = nn.Parameter(torch.randn(d_model) * 0.02)  # stands in for a camera the robot lacks
        self.state_mlp = nn.Sequential(nn.Linear(2 * K, d_model), nn.GELU(), nn.Linear(d_model, d_model))

    def tokenize(self, texts: list[str]) -> tuple[Tensor, Tensor]:
        raise NotImplementedError

    def embed_text(self, ids: Tensor) -> Tensor:
        raise NotImplementedError

    def run(self, embeds: Tensor, mask: Tensor) -> Tensor:
        raise NotImplementedError

    def assemble(self, batch: dict, extra_token: Tensor | None = None) -> tuple[Tensor, Tensor]:
        img = self.img_proj(batch["img_feats"]) + self.camera_emb[None, :, None]  # [B, C, T, d]
        B, C, T, d = img.shape
        present = batch["cam_mask"][:, :, None, None]
        first = torch.zeros(T, dtype=torch.bool, device=img.device)
        first[0] = True
        img = torch.where(present, img, torch.where(first[:, None], self.absent, torch.zeros_like(img)))
        img_mask = batch["cam_mask"][:, :, None] | first  # an absent camera keeps one visible token

        state_in = torch.cat([batch["state"] * batch["state_mask"], batch["state_mask"].float()], dim=-1)
        parts = [img.reshape(B, C * T, d), self.embed_text(batch["instruction_ids"]), self.state_mlp(state_in)[:, None]]
        masks = [img_mask.reshape(B, C * T), batch["instruction_mask"].bool(), img_mask.new_ones(B, 1)]
        if extra_token is not None:
            parts.append(extra_token)
            masks.append(img_mask.new_ones(B, 1))
        return torch.cat(parts, dim=1), torch.cat(masks, dim=1)

    def encode(self, batch: dict, extra_token: Tensor | None = None) -> tuple[Tensor, Tensor]:
        embeds, mask = self.assemble(batch, extra_token)
        return self.run(embeds, mask), mask


class Backbone(ContextEncoder):
    """SmolVLM2's language model, cut to its first `num_lm_layers` layers (as SmolVLA does), with LoRA adapters.
    Image features arrive pre-computed from the frozen vision encoder, already in the LM's embedding space."""

    def __init__(self, model_id: str = SMOLVLM2, num_lm_layers: int = 16, lora_r: int = 16, lora_alpha: int = 32,
                 lora_dropout: float = 0.05, max_text_len: int = 48):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        full = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=torch.float32)
        hidden = full.config.text_config.hidden_size
        super().__init__(d_model=hidden, d_img=hidden)

        lm = full.model.text_model
        lm.layers = lm.layers[:num_lm_layers]
        lm.config.num_hidden_layers = num_lm_layers
        lm.requires_grad_(False)
        lora = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        self.lm = get_peft_model(lm, lora)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.max_text_len = max_text_len

    def tokenize(self, texts: list[str]) -> tuple[Tensor, Tensor]:
        out = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_text_len, return_tensors="pt")
        return out.input_ids, out.attention_mask.bool()

    def embed_text(self, ids: Tensor) -> Tensor:
        return self.lm.base_model.model.embed_tokens(ids)

    def run(self, embeds: Tensor, mask: Tensor) -> Tensor:
        return self.lm(inputs_embeds=embeds, attention_mask=mask.long()).last_hidden_state


class TinyBackbone(ContextEncoder):
    """Same interface, one small transformer layer and a hashing tokenizer: for tests and quick CPU runs."""

    def __init__(self, d_model: int = 32, d_img: int = 32, vocab: int = 1000):
        super().__init__(d_model, d_img)
        self.vocab = vocab
        self.embed = nn.Embedding(vocab, d_model)
        self.layer = nn.TransformerEncoderLayer(d_model, nhead=4, dim_feedforward=64, batch_first=True)

    def tokenize(self, texts: list[str]) -> tuple[Tensor, Tensor]:
        words = [t.lower().split() for t in texts]
        width = max(len(w) for w in words)
        ids = torch.zeros(len(texts), width, dtype=torch.long)
        mask = torch.zeros(len(texts), width, dtype=torch.bool)
        for i, ws in enumerate(words):
            ids[i, : len(ws)] = torch.tensor([sum(map(ord, w)) % self.vocab for w in ws])
            mask[i, : len(ws)] = True
        return ids, mask

    def embed_text(self, ids: Tensor) -> Tensor:
        return self.embed(ids)

    def run(self, embeds: Tensor, mask: Tensor) -> Tensor:
        return self.layer(embeds, src_key_padding_mask=~mask)
