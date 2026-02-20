from sklearn.model_selection import train_test_split
from config.config import TEST_SIZE, RANDOM_STATE, TARGET_COLUMN

def split_data(df):
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    
    return train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )