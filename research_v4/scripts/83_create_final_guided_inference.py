from pathlib import Path

p = Path("src/predict_guided_report.py")
s = p.read_text(encoding="utf-8-sig")

# File moved from research_v4/caption to src,
# so project root calculation changes.
s = s.replace(
    'ROOT = Path(__file__).resolve().parents[2]',
    'ROOT = Path(__file__).resolve().parent.parent'
)

# Import model from research_v4/caption.
s = s.replace(
    'from transformer_model import RadiologyTransformer',
    '''import sys

CAPTION_DIR = (
    Path(__file__).resolve().parent.parent
    / "research_v4"
    / "caption"
)

if str(CAPTION_DIR) not in sys.path:
    sys.path.insert(0, str(CAPTION_DIR))

from transformer_model import RadiologyTransformer'''
)

# Frozen R4 checkpoint.
s = s.replace(
    '''ROOT / "models/research_v4/caption/"
    "densenet_transformer_seed42_ep5.pth"''',
    '''ROOT / "models/research_v4/caption/"
    "densenet_guided_transformer_seed42_ep5.pth"'''
)

# Replace CLI main with reusable application helper.
main_start = s.find("def main():")

if main_start < 0:
    raise RuntimeError("main() not found")

replacement = r'''def generate_guided_report(
    image_path,
    finding_scores,
    finding_support,
    threads=2
):
    """
    Generate an impression using the frozen R4 Guided Transformer.

    finding_scores:
        eight classifier scores in the fixed CLASSES order.

    finding_support:
        eight binary support-mask values in the same order.
    """

    inference = TransformerInference(
        DEFAULT_CHECKPOINT,
        threads
    )

    if not inference.guided:
        raise ValueError(
            "Expected frozen guided Transformer checkpoint."
        )

    return inference.generate_report(
        image_path,
        finding_scores=finding_scores,
        finding_support=finding_support
    )


if __name__ == "__main__":
    raise SystemExit(
        "This module is intended to be called by the final application."
    )
'''

s = s[:main_start] + replacement

p.write_text(
    s,
    encoding="utf-8"
)

print("Frozen R4 inference module created.")
