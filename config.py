import torch

# ── GPU Configuration ────────────────────────────────
DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True   # Speed boost for fixed input sizes

# ── Training Hyperparameters ─────────────────────────
LEARNING_RATE   = 2e-4
BATCH_SIZE      = 16        # RTX 3050 handles this comfortably
NUM_EPOCHS      = 200
IMAGE_SIZE      = 256
L1_LAMBDA       = 100       # Weight of L1 loss

# ── Paths ────────────────────────────────────────────
CHECKPOINT_DIR  = "checkpoints"
SAVE_FREQ       = 5         # Save samples every N epochs

print(f"Using device: {DEVICE}")
if DEVICE == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")