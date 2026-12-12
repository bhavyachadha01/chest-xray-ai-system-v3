import torch
from research_v4.caption.transformer_model import RadiologyTransformer

torch.set_num_threads(2)

for guided in [False, True]:

    model = RadiologyTransformer(
        vocab_size=1344,
        pad_id=0,
        guided=guided,
        pretrained=False
    )

    model.eval()

    images = torch.randn(1, 3, 224, 224)
    tokens = torch.tensor([[1, 10, 20, 2]])

    with torch.inference_mode():

        if guided:

            scores = torch.rand(1, 8)
            support = torch.ones(1, 8)

            output = model(
                images, tokens, scores, support
            )

        else:

            output = model(images, tokens)

    print("Guided:", guided)
    print("Output shape:", output.shape)
    print("Total parameters:", sum(
        p.numel() for p in model.parameters()
    ))
    print("Trainable parameters:", sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    ))

    assert output.shape == (1, 4, 1344)

    print("Forward pass: PASSED")
    del model

print("\nTRANSFORMER ARCHITECTURE TEST COMPLETE")
