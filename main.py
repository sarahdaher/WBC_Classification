import os
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from config import DATA_ROOT, GROUP_MAP, NUM_GROUPS
from models import ConvNeXtWBC, ResNetWBC, SimpleCNN
from train import train_convnext_kfold, train_simple, finetune_convnext_kfold
from evaluate import evaluate_oof
from predict import predict_ensemble


def load_data():
    df = pd.read_csv(os.path.join(DATA_ROOT, 'train_metadata.csv'))
    df['group'] = df['label'].map(GROUP_MAP)
    le = LabelEncoder()
    df['label_encoded'] = le.fit_transform(df['label'])
    return df, le


def main():
    df, le = load_data()

    # --- Choix du modèle ---
    # Option A : ConvNeXt +grouping + K-Fold (+fine tuning que j'ai rajouté a la fin pour affiner la matrice deconfusion)
    train_convnext_kfold(df, le, ConvNeXtWBC, use_clahe=True, tag="convnext")
    #!!Fine-tuning depuis les meilleurs poids
    #finetune_convnext_kfold(df, le, ConvNeXtWBC,src_tag="convnext",dst_tag="convnext_funetuned",lr=2e-5, epochs=10)

    # Option B : ResNet simple (plus rapide)
    # train_simple(df, le, ResNetWBC, tag="resnet")

    # Option C : CNN maison (baseline)
    # train_simple(df, le, SimpleCNN, tag="simple_cnn")

    evaluate_oof(df, le, ConvNeXtWBC, tag="convnext", use_clahe=True)

    test_df = pd.read_csv(os.path.join(DATA_ROOT, 'test_metadata.csv'))
    predict_ensemble(test_df, le, ConvNeXtWBC, tag="convnext", use_clahe=True)


if __name__ == "__main__":
    main()