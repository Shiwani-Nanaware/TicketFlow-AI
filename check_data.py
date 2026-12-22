import sys
sys.path.insert(0, 'backend')
from ml.data_loader import load_training_data, train_val_test_split

print("Loading synthetic training data...")
df = load_training_data(use_synthetic=True)
print(f"Total samples: {len(df)}")
print(f"\nCategory distribution:")
print(df['category'].value_counts())
print(f"\nPriority distribution:")
print(df['priority'].value_counts())

print("\nSplitting data (70/15/15)...")
train_df, val_df, test_df = train_val_test_split(df)
print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
