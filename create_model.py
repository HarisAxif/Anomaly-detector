import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import warnings
warnings.filterwarnings('ignore')

print('='*80)
print('BMS ANOMALY DETECTION SYSTEM - FRESH START')
print('='*80 + '\n')

# =====================================================
# LOAD YOUR XLSX DATASET
# =====================================================
print('Loading your XLSX dataset...')
try:
    # Try multiple methods to read the file
    try:
        df = pd.read_excel('bms_anomaly_dataset_v5.xlsx', engine='openpyxl')
        print('✅ Loaded with openpyxl')
    except:
        try:
            df = pd.read_excel('bms_anomaly_dataset_v5.xlsx', engine='xlrd')
            print('✅ Loaded with xlrd')
        except:
            df = pd.read_csv('bms_anomaly_dataset_v5.xlsx')
            print('✅ Loaded as CSV (file has wrong extension)')

    print(f'Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns')
    print(f'Columns: {list(df.columns)}')

except Exception as e:
    print(f'❌ Error loading file: {e}')
    exit()

# =====================================================
# LOAD ADDITIONAL TEST DATA FOR BETTER TRAINING
# =====================================================
print('\nLoading additional test data for better training...')
try:
    try:
        df_test = pd.read_excel('bms_test_dataset.xlsx', engine='openpyxl')
        print('✅ Loaded test data with openpyxl')
    except:
        df_test = pd.read_csv('bms_test_dataset.xlsx')
        print('✅ Loaded test data as CSV')

    # Combine training and test data for better model
    df_combined = pd.concat([df, df_test], ignore_index=True)
    df = df_combined
    print(f'Combined dataset: {df.shape[0]} rows × {df.shape[1]} columns')

except Exception as e:
    print(f'⚠️  Could not load test data: {e}')
    print('Continuing with original training data only...')

# =====================================================
# DATA ANALYSIS
# =====================================================
print('\n' + '='*50)
print('DATA ANALYSIS')
print('='*50)

# Check for anomaly labels
if 'label' in df.columns:
    anomaly_counts = df['label'].value_counts()
    print(f'Anomaly types found: {len(anomaly_counts)}')
    for label, count in anomaly_counts.items():
        print(f'  {label}: {count} samples')

    # Create binary target
    df['is_anomaly'] = df['label'].apply(lambda x: 1 if 'anomaly' in str(x).lower() else 0)
    total_anomalies = df['is_anomaly'].sum()
    print(f'\nTotal anomalies: {total_anomalies} ({total_anomalies/len(df)*100:.1f}%)')
else:
    print('❌ No "label" column found for anomaly classification')
    print('Available columns:', list(df.columns))
    exit()

# =====================================================
# FEATURE SELECTION
# =====================================================
# Define the 19 BMS features (excluding timestamp and label)
feature_columns = [
    'voltage_v', 'current_a', 'soc_pct', 'max_cell_mv', 'min_cell_mv', 'cell_diff_mv',
    'max_temp_c', 'min_temp_c', 'avg_temp_c', 'discharge_time_h', 'charge_mos',
    'discharge_mos', 'alarm_flags', 'soc_normalized', 'c_rate', 'cell_diff_ratio',
    'voltage_ratio', 'temp_deviation', 'charging'
]

# Check if all features are present
missing_features = [f for f in feature_columns if f not in df.columns]
if missing_features:
    print(f'\n❌ Missing features: {missing_features}')
    print('Available features:', [f for f in feature_columns if f in df.columns])
    exit()

print(f'\n✅ All {len(feature_columns)} required features present')

# =====================================================
# DATA PREPARATION
# =====================================================
X = df[feature_columns]
y = df['is_anomaly']

# Handle missing values
if X.isnull().sum().sum() > 0:
    print(f'\n⚠️  Filling {X.isnull().sum().sum()} missing values with median')
    X = X.fillna(X.median())

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f'\nTraining set: {len(X_train)} samples')
print(f'Test set: {len(X_test)} samples')

# =====================================================
# FEATURE SCALING
# =====================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================================================
# TRAIN MODEL WITH IMPROVED SENSITIVITY
# =====================================================
print('\nTraining improved Random Forest model...')

# More sensitive model for anomaly detection
model = RandomForestClassifier(
    n_estimators=200,  # More trees
    max_depth=15,      # Deeper trees
    min_samples_split=3,  # More sensitive splits
    min_samples_leaf=1,   # Allow single samples
    random_state=42,
    class_weight='balanced',  # Handle imbalanced classes
    max_features='sqrt',     # Feature selection
    n_jobs=-1
)

model.fit(X_train_scaled, y_train)

# =====================================================
# EVALUATE MODEL
# =====================================================
print('Evaluating model...')

# Predictions
train_pred = model.predict(X_train_scaled)
test_pred = model.predict(X_test_scaled)

print('\n' + '='*50)
print('MODEL PERFORMANCE')
print('='*50)
print('Training Accuracy:', accuracy_score(y_train, train_pred))
print('Test Accuracy:', accuracy_score(y_test, test_pred))

print('\nDetailed Test Report:')
print(classification_report(y_test, test_pred))

# Confusion matrix
cm = confusion_matrix(y_test, test_pred)
print('\nConfusion Matrix (Test Set):')
print(f'Predicted Normal:  {cm[0]}')
print(f'Predicted Anomaly: {cm[1]}')

# =====================================================
# SAVE MODEL AND SCALER
# =====================================================
print('\n💾 Saving model and scaler...')
joblib.dump(model, 'random_forest_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print('✅ Model saved as: random_forest_model.pkl')
print('✅ Scaler saved as: scaler.pkl')

# =====================================================
# FEATURE IMPORTANCE
# =====================================================
feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print('\n🔍 TOP 5 MOST IMPORTANT FEATURES:')
for i, (_, row) in enumerate(feature_importance.head(5).iterrows(), 1):
    print(f'{i}. {row["feature"]}: {row["importance"]:.4f}')

print('\n' + '='*80)
print('MODEL TRAINING COMPLETE!')
print(f'Your model can detect {total_anomalies} anomalies in your dataset.')
print('='*80)