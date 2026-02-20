# main.py

from src.data_load import load_data
from src.preprocess import split_data
from src.encoding import target_encoding
from src.model_training import train_model
from src.evaluate import evaluate_model
from config.config import DATA_PATH, TARGET_COLUMN


def main():

    # 1️⃣ Load Data
    df = load_data(DATA_PATH)

    # 2️⃣ Train-Test Split
    X_train, X_test, y_train, y_test = split_data(df)

    # 3️⃣ Combine target temporarily (for encoding)
    train_df = X_train.copy()
    train_df[TARGET_COLUMN] = y_train

    test_df = X_test.copy()
    test_df[TARGET_COLUMN] = y_test

    # 4️⃣ Apply Target Encoding
    train_df, test_df = target_encoding(
        train_df,
        test_df,
        column="user_id",
        target=TARGET_COLUMN
    )

    # 5️⃣ Separate again
    X_train = train_df.drop(columns=[TARGET_COLUMN])
    y_train = train_df[TARGET_COLUMN]

    X_test = test_df.drop(columns=[TARGET_COLUMN])
    y_test = test_df[TARGET_COLUMN]

    # 6️⃣ Train Model
    model = train_model(X_train, y_train)

    # 7️⃣ Evaluate
    acc = evaluate_model(model, X_test, y_test)

    print(f"Model Accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()