def target_encoding(train_df, test_df, column, target):

    means = train_df.groupby(column)[target].mean()

    train_df[column] = train_df[column].map(means)
    test_df[column] = test_df[column].map(means)

    global_mean = train_df[target].mean()

    # FIXED VERSION
    test_df[column] = test_df[column].fillna(global_mean)

    return train_df, test_df