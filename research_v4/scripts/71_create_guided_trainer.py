from pathlib import Path

p = Path("research_v4/caption/train_guided_transformer.py")
s = p.read_text(encoding="utf-8-sig")

# ------------------------------------------------------------
# PATH CONSTANTS
# ------------------------------------------------------------

needle = 'VOCAB_PATH = ROOT / "data/vocab.json"'

replacement = '''VOCAB_PATH = ROOT / "data/vocab.json"

GUIDED_DIR = ROOT / "research_v4/caption/guided_v2"

STRICT_GUIDANCE_PATH = (
    ROOT /
    "research_v4/caption/oof_guidance/final/"
    "oof_classifier_guidance_supported.csv"
)

GUIDED_TRAIN_CSV = (
    GUIDED_DIR /
    "guided_transformer_train.csv"
)

GUIDED_TRAIN_TOKENS = (
    GUIDED_DIR /
    "guided_transformer_train_tokens.npy"
)

GUIDED_VAL_CSV = (
    GUIDED_DIR /
    "guided_transformer_val.csv"
)

GUIDED_VAL_TOKENS = (
    DATA_DIR /
    "transformer_val_tokens.npy"
)

CLASSES = [
    "atelectasis",
    "cardiomegaly",
    "emphysema",
    "opacity",
    "pneumothorax",
    "pleural_effusion",
    "nodule",
    "scarring"
]'''

if needle not in s:
    raise RuntimeError("VOCAB_PATH insertion point not found.")

s = s.replace(needle, replacement, 1)

# ------------------------------------------------------------
# TITLE
# ------------------------------------------------------------

s = s.replace(
    'print("INDEPENDENT RADIOLOGY TRANSFORMER TRAINING")',
    'print("CLASSIFIER-GUIDED RADIOLOGY TRANSFORMER TRAINING")',
    1
)

# ------------------------------------------------------------
# REPLACE DATASET + DATA BLOCK
# ------------------------------------------------------------

start_marker = "# ============================================================\n# DATASET\n# ============================================================"

end_marker = "# ============================================================\n# MODEL\n# ============================================================"

start = s.find(start_marker)
end = s.find(end_marker)

if start < 0 or end < 0 or end <= start:
    raise RuntimeError("Dataset/data block markers not found.")

new_data_block = r'''# ============================================================
# GUIDED DATASET
# ============================================================

class GuidedTransformerDataset(Dataset):

    def __init__(
        self,
        csv_path,
        token_path,
        strict_guidance_path=None
    ):

        self.df = pd.read_csv(csv_path)

        self.tokens = np.load(
            token_path,
            mmap_mode="r"
        )

        if len(self.df) != len(self.tokens):
            raise ValueError(
                f"CSV/token length mismatch: "
                f"{len(self.df)} vs {len(self.tokens)}"
            )

        if self.tokens.shape[1] != MAX_LENGTH:
            raise ValueError(
                "Unexpected token sequence length."
            )

        if "image_path" not in self.df.columns:
            raise ValueError(
                "image_path column missing."
            )

        if self.df["image_id"].duplicated().any():
            raise ValueError(
                "Duplicate image IDs."
            )

        score_columns = [
            f"{disease}_score"
            for disease in CLASSES
        ]

        support_columns = [
            f"{disease}_support"
            for disease in CLASSES
        ]

        # Training must use the corrected strict OOF guidance,
        # replacing any older guidance columns in the CSV.
        if strict_guidance_path is not None:

            guidance = pd.read_csv(
                strict_guidance_path
            )

            if guidance["image_id"].duplicated().any():
                raise ValueError(
                    "Duplicate strict-guidance image IDs."
                )

            required_guidance = (
                ["image_id"]
                + score_columns
                + support_columns
            )

            missing = [
                column
                for column in required_guidance
                if column not in guidance.columns
            ]

            if missing:
                raise ValueError(
                    f"Strict guidance missing: {missing}"
                )

            base = self.df.drop(
                columns=[
                    column
                    for column in (
                        score_columns
                        + support_columns
                    )
                    if column in self.df.columns
                ]
            )

            self.df = base.merge(
                guidance[required_guidance],
                on="image_id",
                how="left",
                validate="one_to_one"
            )

            if len(self.df) != len(self.tokens):
                raise ValueError(
                    "Strict-guidance merge changed row count."
                )

        missing = [
            column
            for column in (
                score_columns
                + support_columns
            )
            if column not in self.df.columns
        ]

        if missing:
            raise ValueError(
                f"Guidance columns missing: {missing}"
            )

        self.scores = self.df[
            score_columns
        ].to_numpy(
            dtype=np.float32
        )

        self.support = self.df[
            support_columns
        ].to_numpy(
            dtype=np.float32
        )

        if not np.isfinite(
            self.scores
        ).all():
            raise ValueError(
                "Non-finite guidance scores."
            )

        if (
            (self.scores < 0)
            | (self.scores > 1)
        ).any():
            raise ValueError(
                "Guidance scores outside [0,1]."
            )

        if not np.isin(
            self.support,
            [0, 1]
        ).all():
            raise ValueError(
                "Support mask must be binary."
            )

        print(
            f"Loaded {Path(csv_path).name}: "
            f"{len(self.df)} images"
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = Path(
            str(row["image_path"])
        )

        if not image_path.is_absolute():
            image_path = ROOT / image_path

        if not image_path.exists():
            raise FileNotFoundError(
                image_path
            )

        with Image.open(
            image_path
        ) as image:

            image = image.convert("RGB")

            image = image_transform(
                image
            )

        tokens = torch.tensor(
            np.array(
                self.tokens[index],
                dtype=np.int64
            ),
            dtype=torch.long
        )

        scores = torch.tensor(
            self.scores[index],
            dtype=torch.float32
        )

        support = torch.tensor(
            self.support[index],
            dtype=torch.float32
        )

        return (
            image,
            tokens,
            scores,
            support
        )


# ============================================================
# DATA
# ============================================================

train_dataset = GuidedTransformerDataset(
    GUIDED_TRAIN_CSV,
    GUIDED_TRAIN_TOKENS,
    strict_guidance_path=STRICT_GUIDANCE_PATH
)

val_dataset = GuidedTransformerDataset(
    GUIDED_VAL_CSV,
    GUIDED_VAL_TOKENS
)

if len(train_dataset) != 3257:
    raise ValueError(
        f"Expected 3257 guided training images, "
        f"got {len(train_dataset)}"
    )

if len(val_dataset) != 732:
    raise ValueError(
        f"Expected 732 guided validation images, "
        f"got {len(val_dataset)}"
    )

train_loader = DataLoader(
    train_dataset,
    batch_size=args.batch_size,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=args.batch_size,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)


'''

s = (
    s[:start]
    + new_data_block
    + s[end:]
)

# ------------------------------------------------------------
# GUIDED MODEL
# ------------------------------------------------------------

old_model = '''    guided=False,
    pretrained=True'''

new_model = '''    guided=True,
    pretrained=True'''

if old_model not in s:
    raise RuntimeError(
        "Model guided=False block not found."
    )

s = s.replace(
    old_model,
    new_model,
    1
)

# ------------------------------------------------------------
# TRAIN FUNCTION
# ------------------------------------------------------------

train_start = s.find(
    "def train_epoch():"
)

train_end = s.find(
    "# ============================================================\n# VALIDATION FUNCTION",
    train_start
)

if train_start < 0 or train_end < 0:
    raise RuntimeError(
        "Training function markers not found."
    )

new_train = r'''def train_epoch():

    model.train()

    total_loss = 0.0
    total_batches = 0

    for batch_index, (
        images,
        tokens,
        finding_scores,
        finding_support
    ) in enumerate(train_loader, 1):

        images = images.to(
            device,
            non_blocking=True
        )

        tokens = tokens.to(
            device,
            non_blocking=True
        )

        finding_scores = finding_scores.to(
            device,
            non_blocking=True
        )

        finding_support = finding_support.to(
            device,
            non_blocking=True
        )

        inputs = tokens[:, :-1]
        targets = tokens[:, 1:]

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(
            images,
            inputs,
            finding_scores=finding_scores,
            finding_support=finding_support
        )

        loss = criterion(
            logits.reshape(
                -1,
                VOCAB_SIZE
            ),
            targets.reshape(-1)
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Non-finite training loss."
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP
        )

        optimizer.step()

        total_loss += float(
            loss.item()
        )

        total_batches += 1

        if (
            batch_index == 1
            or batch_index % 100 == 0
            or batch_index == len(train_loader)
        ):

            print(
                f"  train batch "
                f"{batch_index}/"
                f"{len(train_loader)} "
                f"loss={loss.item():.4f}"
            )

    return (
        total_loss /
        max(total_batches, 1)
    )


'''

s = (
    s[:train_start]
    + new_train
    + s[train_end:]
)

# ------------------------------------------------------------
# VALIDATION FUNCTION
# ------------------------------------------------------------

val_start = s.find(
    "@torch.no_grad()\ndef validate():"
)

val_end = s.find(
    "# ============================================================\n# OUTPUT PATHS",
    val_start
)

if val_start < 0 or val_end < 0:
    raise RuntimeError(
        "Validation function markers not found."
    )

new_val = r'''@torch.no_grad()
def validate():

    model.eval()

    total_loss = 0.0
    total_batches = 0

    for (
        images,
        tokens,
        finding_scores,
        finding_support
    ) in val_loader:

        images = images.to(
            device,
            non_blocking=True
        )

        tokens = tokens.to(
            device,
            non_blocking=True
        )

        finding_scores = finding_scores.to(
            device,
            non_blocking=True
        )

        finding_support = finding_support.to(
            device,
            non_blocking=True
        )

        inputs = tokens[:, :-1]
        targets = tokens[:, 1:]

        logits = model(
            images,
            inputs,
            finding_scores=finding_scores,
            finding_support=finding_support
        )

        loss = criterion(
            logits.reshape(
                -1,
                VOCAB_SIZE
            ),
            targets.reshape(-1)
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Non-finite validation loss."
            )

        total_loss += float(
            loss.item()
        )

        total_batches += 1

    return (
        total_loss /
        max(total_batches, 1)
    )


'''

s = (
    s[:val_start]
    + new_val
    + s[val_end:]
)

# ------------------------------------------------------------
# OUTPUT NAME
# ------------------------------------------------------------

old_run = '''RUN_NAME = (
    f"densenet_transformer_"
    f"seed{args.seed}_ep{args.epochs}"
)'''

new_run = '''RUN_NAME = (
    f"densenet_guided_transformer_"
    f"seed{args.seed}_ep{args.epochs}"
)'''

if old_run not in s:
    raise RuntimeError(
        "RUN_NAME block not found."
    )

s = s.replace(
    old_run,
    new_run,
    1
)

# ------------------------------------------------------------
# CHECKPOINT FLAG
# ------------------------------------------------------------

old_flag = '''            "guided":
                False,'''

new_flag = '''            "guided":
                True,

            "guidance_source":
                "strict_study_grouped_oof_resnet50",

            "support_threshold_source":
                "aligned_validation_maximum_f1",'''

if old_flag not in s:
    raise RuntimeError(
        "Checkpoint guided flag not found."
    )

s = s.replace(
    old_flag,
    new_flag,
    1
)

p.write_text(
    s,
    encoding="utf-8"
)

print(
    "Guided Transformer trainer created:"
)
print(p)
