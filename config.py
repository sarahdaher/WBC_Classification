import torch

DATA_ROOT = "IMA205-challenge"
TRAIN_DIR = f"{DATA_ROOT}/train"
TEST_DIR  = f"{DATA_ROOT}/test"
SAVE_DIR  = "WBC_Models"

IMG_SIZE   = 224
BATCH_SIZE = 32
LR         = 1e-4
EPOCHS     = 30
K_FOLDS    = 5
NUM_WORKERS = 4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GROUP_MAP = {
    'MY': 0, 'MMY': 0, 'PMY': 0, 'BNE': 0,
    'LY': 1, 'VLY': 1, 'PLY': 1,
    'MO': 2, 'PC': 2,
    'SNE': 3, 'EO': 4, 'BL': 5, 'BA': 6
}
NUM_GROUPS = 7