import argparse
import json
from pathlib import Path

import torch

from PIL import Image
from torchvision import transforms

from transformer_model_decodefix import RadiologyTransformer

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CHECKPOINT = (
    ROOT / "models/research_v4/caption/"
    "densenet_transformer_seed42_ep5.pth"
)

VOCAB_PATH = ROOT / "data/vocab.json"


class TransformerInference:

    def __init__(self, checkpoint_path=DEFAULT_CHECKPOINT, threads=8):

        torch.set_num_threads(threads)

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.is_absolute():
            checkpoint_path = ROOT / checkpoint_path

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        with open(VOCAB_PATH, encoding="utf-8-sig") as f:
            vocab = json.load(f)

        self.word2idx = vocab["word2idx"]

        self.idx2word = {
            int(index): word
            for word, index in self.word2idx.items()
        }

        self.checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        c = self.checkpoint

        assert c["vocab_size"] == len(self.word2idx)

        self.pad_id = self.word2idx["<pad>"]
        self.start_id = self.word2idx["<start>"]
        self.end_id = self.word2idx["<end>"]

        assert c["pad_id"] == self.pad_id
        assert c["start_id"] == self.start_id
        assert c["end_id"] == self.end_id

        self.max_length = c["max_length"]

        self.guided = c.get("guided", False)

        self.model = RadiologyTransformer(
            vocab_size=c["vocab_size"],
            pad_id=c["pad_id"],
            d_model=c["d_model"],
            nhead=c["nhead"],
            num_layers=c["num_layers"],
            guided=self.guided,
            pretrained=False
        )

        self.model.load_state_dict(
            c["model_state_dict"],
            strict=True
        )

        self.model = self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ])

    def prepare_image(self, image_path):

        with Image.open(image_path) as image:

            tensor = self.transform(
                image.convert("RGB")
            )

        return tensor.unsqueeze(0).to(self.device)

    def decode_tokens(self, tokens):

        words = []

        for token in tokens:

            token = int(token)

            if token == self.end_id:
                break

            if token in [self.pad_id, self.start_id]:
                continue

            words.append(
                self.idx2word.get(token, "<unk>")
            )

        return " ".join(words)

    @torch.inference_mode()
    def generate_report(
        self,
        image_path,
        finding_scores=None,
        finding_support=None
    ):

        image = self.prepare_image(image_path)

        if self.guided:

            if finding_scores is None or finding_support is None:
                raise ValueError(
                    "Guided model requires finding scores "
                    "and support masks."
                )

            finding_scores = torch.as_tensor(
                finding_scores,
                dtype=torch.float32,
                device=self.device
            ).reshape(1, 8)

            finding_support = torch.as_tensor(
                finding_support,
                dtype=torch.float32,
                device=self.device
            ).reshape(1, 8)

            if not torch.isfinite(finding_scores).all():
                raise ValueError("Invalid finding scores.")

            if not (
                (finding_scores >= 0)
                & (finding_scores <= 1)
            ).all():
                raise ValueError("Scores must be between 0 and 1.")

            if not (
                (finding_support == 0)
                | (finding_support == 1)
            ).all():
                raise ValueError("Support mask must be binary.")

        tokens = self.model.generate(
            images=image,
            start_id=self.start_id,
            end_id=self.end_id,
            max_length=self.max_length,
            finding_scores=finding_scores,
            finding_support=finding_support
        )

        return self.decode_tokens(
            tokens[0].cpu().tolist()
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("image")

    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT)
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=8
    )

    args = parser.parse_args()

    inference = TransformerInference(
        args.checkpoint,
        args.threads
    )

    print("=" * 65)
    print("TRANSFORMER RADIOLOGY IMPRESSION GENERATOR")
    print("=" * 65)

    print("Device:", inference.device)
    print("Image:", args.image)
    print("Checkpoint epoch:", inference.checkpoint["epoch"])
    print("Validation loss:",
          inference.checkpoint["validation_loss"])

    report = inference.generate_report(args.image)

    print("\nGENERATED IMPRESSION")
    print("-" * 65)

    print(report if report.strip() else "[Empty output]")

    print("-" * 65)

    print("\nResearch prototype.")
    print("Generated impressions require professional review.")
    print("A normal-sounding impression cannot rule out disease.")


if __name__ == "__main__":
    main()
