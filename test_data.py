import pandas as pd
import numpy as np
import joblib
import sys
import warnings
warnings.filterwarnings('ignore')

print('='*80)
print('TEST YOUR BMS DATA - Anomaly Detection')
print('='*80 + '\n')

# =====================================================
# LOAD TRAINED MODEL
# =====================================================
try:
    scaler = joblib.load('scaler.pkl')
    model = joblib.load('random_forest_model.pkl')
    print('✅ Model loaded successfully!')
except FileNotFoundError:
    print('❌ Error: Model files not found!')
    print('   Run create_model.py first to train the model.')
    exit()

# =====================================================
# REQUIRED FEATURES
# =====================================================
REQUIRED_FEATURES = [
    'voltage_v', 'current_a', 'soc_pct', 'max_cell_mv',
    'min_cell_mv', 'cell_diff_mv', 'max_temp_c', 'min_temp_c',
    'avg_temp_c', 'discharge_time_h', 'charge_mos', 'discharge_mos',
    'alarm_flags', 'soc_normalized', 'c_rate', 'cell_diff_ratio',
    'voltage_ratio', 'temp_deviation', 'charging'
]

print(f'✅ Required features: {len(REQUIRED_FEATURES)}')

# =====================================================
# FUNCTION TO PREDICT ANOMALIES
# =====================================================
def predict_anomalies_from_file(file_path):
    """
    Load CSV or Excel file and predict anomalies for each row
    """
    try:
        # Check file extension and try multiple reading methods
        if file_path.lower().endswith(('.xlsx', '.xls')):
            # Try Excel engines first
            try:
                df = pd.read_excel(file_path, engine='openpyxl')
                print(f'✅ Loaded Excel file: {file_path}')
            except Exception as e1:
                try:
                    df = pd.read_excel(file_path, engine='xlrd')
                    print(f'✅ Loaded Excel file: {file_path}')
                except Exception as e2:
                    # Fall back to CSV reading
                    try:
                        df = pd.read_csv(file_path)
                        print(f'✅ Loaded as CSV: {file_path} (wrong extension)')
                    except Exception as e3:
                        print(f'❌ Cannot read file: {file_path}')
                        print(f'   Excel error: {e1}')
                        print(f'   CSV error: {e3}')
                        return None
        else:
            # Load as CSV
            df = pd.read_csv(file_path)
            print(f'✅ Loaded CSV file: {file_path}')

        print(f'   Rows: {len(df)}, Columns: {len(df.columns)}')

        # Check if all required features are present
        missing_features = [f for f in REQUIRED_FEATURES if f not in df.columns]
        if missing_features:
            print(f'❌ Missing features: {missing_features}')
            return None

        # Select only required features
        X = df[REQUIRED_FEATURES]

        # Handle missing values
        if X.isnull().sum().sum() > 0:
            print(f'⚠️  Filling {X.isnull().sum().sum()} missing values')
            X = X.fillna(X.mean())

        # Scale the data
        X_scaled = scaler.transform(X)

        # Make predictions
        predictions = model.predict(X_scaled)
        probabilities = model.predict_proba(X_scaled)

        # Create results DataFrame
        results = df.copy()
        results['Prediction'] = ['Anomaly' if p == 1 else 'Normal' for p in predictions]
        results['Anomaly_Probability'] = probabilities[:, 1]
        results['Normal_Probability'] = probabilities[:, 0]
        results['Confidence'] = np.max(probabilities, axis=1)

        return results

    except Exception as e:
        print(f'❌ Error processing file: {e}')
        return None

# =====================================================
# MAIN TESTING LOGIC
# =====================================================
# Check if file path is provided as command line argument
if len(sys.argv) > 1:
    file_path = sys.argv[1]
    print(f'Using file: {file_path}')

    # Check if file exists
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            pass
    except FileNotFoundError:
        print(f'❌ File not found: {file_path}')
        exit()

    # Process the file
    results = predict_anomalies_from_file(file_path)

    if results is not None:
        # Show summary
        anomaly_count = (results['Prediction'] == 'Anomaly').sum()
        normal_count = (results['Prediction'] == 'Normal').sum()

        print(f'\n📊 PREDICTION SUMMARY:')
        print(f'   Total samples: {len(results)}')
        print(f'   Normal: {normal_count} ({normal_count/len(results)*100:.1f}%)')
        print(f'   Anomalies: {anomaly_count} ({anomaly_count/len(results)*100:.1f}%)')

        # Show each cycle prediction
        print(f'\n🔍 DETAILED PREDICTIONS FOR EACH CYCLE:')
        print(f'   Cycle | Prediction | Anomaly_Prob | Confidence')
        print(f'   ------|------------|--------------|-----------')

        for idx, row in results.iterrows():
            cycle_num = idx + 1
            prediction = row['Prediction']
            anomaly_prob = row['Anomaly_Probability']
            confidence = row['Confidence']

            # Color coding for anomalies
            if prediction == 'Anomaly':
                status = '🚨 Anomaly'
            else:
                status = '✅ Normal '

            print(f'   {cycle_num:6d} | {status} | {anomaly_prob:11.4f} | {confidence:9.4f}')

        # Save results
        output_file = file_path.replace('.xlsx', '_results.csv').replace('.xls', '_results.csv').replace('.csv', '_results.csv')
        results.to_csv(output_file, index=False)
        print(f'\n💾 Results saved to: {output_file}')

        print('\n' + '='*80)
        print('TESTING COMPLETE!')
        print('='*80)

else:
    print('Usage: python test_data.py <file_path>')
    print('Example: python test_data.py bms_anomaly_dataset_v5.xlsx')
    print('Supports both .xlsx and .csv files')