import math
import torch
import torch.nn as nn
from torchvision import models


class RadiologyTransformer(nn.Module):

    def __init__(
        self,
        vocab_size=1344,
        pad_id=0,
        d_model=256,
        nhead=4,
        num_layers=3,
        guided=False,
        pretrained=True
    ):
        super().__init__()

        self.pad_id = pad_id
        self.d_model = d_model
        self.guided = guided

        weights = (
            models.DenseNet121_Weights.DEFAULT
            if pretrained else None
        )

        self.encoder = models.densenet121(
            weights=weights
        ).features

        for p in self.encoder.parameters():
            p.requires_grad = False

        self.pool = nn.AdaptiveAvgPool2d((7, 7))

        self.visual_projection = nn.Linear(
            1024, d_model
        )

        self.visual_position = nn.Parameter(
            torch.zeros(1, 49, d_model)
        )

        self.embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=pad_id
        )

        self.position = nn.Embedding(
            512, d_model
        )

        layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=1024,
            dropout=0.1,
            batch_first=True
        )

        self.decoder = nn.TransformerDecoder(
            layer,
            num_layers=num_layers
        )

        if guided:
            self.finding_projection = nn.Sequential(
                nn.Linear(16, d_model),
                nn.ReLU(),
                nn.Linear(d_model, d_model)
            )

        self.output = nn.Linear(
            d_model, vocab_size
        )

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def encode(
        self,
        images,
        finding_scores=None,
        finding_support=None
    ):
        self.encoder.eval()

        with torch.no_grad():
            features = self.encoder(images)
            features = torch.relu(features)
            features = self.pool(features)

        features = features.flatten(2).transpose(1, 2)

        memory = (
            self.visual_projection(features)
            + self.visual_position
        )

        if self.guided:

            if finding_scores is None or finding_support is None:
                raise ValueError(
                    "Finding scores and support mask required."
                )

            if finding_scores.shape != (images.size(0), 8):
                raise ValueError("Expected eight scores per image.")

            if finding_support.shape != finding_scores.shape:
                raise ValueError("Support mask shape mismatch.")

            guidance = torch.cat([
                finding_scores * finding_support,
                finding_support
            ], dim=-1)

            token = self.finding_projection(
                guidance
            ).unsqueeze(1)

            memory = torch.cat(
                [memory, token], dim=1
            )

        return memory

    def decode(self, tokens, memory):

        length = tokens.size(1)

        positions = torch.arange(
            length,
            device=tokens.device
        ).unsqueeze(0)

        embeddings = (
            self.embedding(tokens)
            * math.sqrt(self.d_model)
            + self.position(positions)
        )

        mask = torch.triu(
            torch.ones(
                length,
                length,
                dtype=torch.bool,
                device=tokens.device
            ),
            diagonal=1
        )

        decoded = self.decoder(
            tgt=embeddings,
            memory=memory,
            tgt_mask=mask,
            tgt_key_padding_mask=tokens.eq(self.pad_id)
        )

        return self.output(decoded)

    def forward(
        self,
        images,
        tokens,
        finding_scores=None,
        finding_support=None
    ):
        memory = self.encode(
            images,
            finding_scores,
            finding_support
        )

        return self.decode(tokens, memory)

    @torch.inference_mode()
    def generate(
        self,
        images,
        start_id,
        end_id,
        max_length=40,
        finding_scores=None,
        finding_support=None
    ):
        self.eval()

        memory = self.encode(
            images,
            finding_scores,
            finding_support
        )

        tokens = torch.full(
            (images.size(0), 1),
            start_id,
            dtype=torch.long,
            device=images.device
        )

        finished = torch.zeros(
            images.size(0),
            dtype=torch.bool,
            device=images.device
        )

        for _ in range(max_length - 1):

            logits = self.decode(tokens, memory)

            step_logits = logits[:, -1].clone()

            # Block immediate token repetition.
            if tokens.size(1) > 1:
                previous = tokens[:, -1]
                step_logits.scatter_(
                    1,
                    previous.unsqueeze(1),
                    float("-inf")
                )

            next_token = step_logits.argmax(dim=-1)

            next_token = torch.where(
                finished,
                torch.full_like(next_token, self.pad_id),
                next_token
            )

            tokens = torch.cat([
                tokens,
                next_token.unsqueeze(1)
            ], dim=1)

            finished = finished | next_token.eq(end_id)

            if finished.all():
                break

        return tokens
