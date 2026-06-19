import fastf1
import pandas as pd
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from tabulate import tabulate

class F1DataLoader:
    def __init__(self, year, cache_dir='cache_dir'):
        self.year = year
        self.cache_dir = cache_dir

        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)

        fastf1.Cache.enable_cache(self.cache_dir)

    def fetch_season_data(self, num_races=22):
        all_results = []
        print(f"Fetching data for {num_races} races of {self.year}. This may take a moment...")

        for round_num in range(1, num_races + 1):
            try:
                session = fastf1.get_session(self.year, round_num, 'R')
                session.load(telemetry=False, weather=False)

                results = session.results
                columns_to_keep = ['DriverNumber', 'TeamName', 'GridPosition', 'Position']
                df = results[columns_to_keep].copy()

                df['Round'] = round_num
                all_results.append(df)
                print(f"Successfully loaded Round {round_num}")
            except Exception as e:
                print(f"Skipped Round {round_num} (Likely cancelled or data unavailable).")

        final_df = pd.concat(all_results, ignore_index=True)
        return final_df


class F1DataProcessor:
    def __init__(self, df):
        self.df = df.copy()

    def clean_and_engineer_features(self):
        print("\nStarting Data Preprocessing...")
        self.df = self.df.dropna(subset=['Position', 'GridPosition'])

        # Target variable: 1, 2, or 3 count as a podium
        self.df['is_podium'] = self.df['Position'].apply(lambda x: 1 if x <= 3.0 else 0)

        X = self.df[['TeamName', 'GridPosition']]
        y = self.df['is_podium']

        return X, y

    def get_preprocessing_pipeline(self):
        categorical_features = ['TeamName']
        numerical_features = ['GridPosition']

        categorical_transformer = OneHotEncoder(handle_unknown='ignore')
        numerical_transformer = StandardScaler()

        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        return preprocessor


class F1PodiumPredictor:
    def __init__(self, preprocessor):
        self.preprocessor = preprocessor

        # Base model
        self.model = RandomForestClassifier(random_state=42, class_weight='balanced')

        # The pipeline ties the data scaling and the model together
        self.pipeline = Pipeline(steps=[
            ('preprocessor', self.preprocessor),
            ('classifier', self.model)
        ])

        # This will hold our optimized model after Grid Search
        self.best_pipeline = None

    def train_and_evaluate(self, X, y):
        print('\nSplitting data and starting Grid Search for Hyperparameter Tuning...')
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # ---------------------------------------------------------
        # THE UPGRADE: Hyperparameter Tuning via GridSearchCV
        # ---------------------------------------------------------
        # We test different numbers of trees (n_estimators) and max depths
        param_grid = {
            'classifier__n_estimators': [50, 100, 200],
            'classifier__max_depth': [None, 5, 10],
            'classifier__min_samples_split': [2, 5]
        }

        # cv=3 means 3-fold cross validation.
        # scoring='f1' ensures it optimizes for F1-Score, not just basic accuracy.
        grid_search = GridSearchCV(self.pipeline, param_grid, cv=3, scoring='f1', n_jobs=-1)
        grid_search.fit(X_train, y_train)

        # Save the best model discovered by the grid search
        self.best_pipeline = grid_search.best_estimator_

        print(f"\n[+] Best Parameters Found: {grid_search.best_params_}")

        # Make predictions using the optimized model
        y_pred = self.best_pipeline.predict(X_test)

        print('\n--- Final Optimized Model Results ---')
        print(classification_report(y_test, y_pred, target_names=['No Podium', 'Podium']))

        return X_test, y_test, y_pred

    def plot_class_balance(self, y):
        print("\nGenerating Class Balance Visualization...")
        fig, ax = plt.subplots(figsize=(6, 4))
        counts = y.value_counts()
        ax.bar(['No Podium (0)', 'Podium (1)'], counts.values, color=['#1f77b4', '#ff7f0e'])
        plt.title('Target Variable Distribution (Data Imbalance)')
        plt.ylabel('Number of Drivers')
        plt.tight_layout()
        plt.savefig('class_imbalance_f1.png')
        print("Saved 'class_imbalance_f1.png'")
        plt.show()

    def plot_visualizations(self, y_test, y_pred):
        print("\nGenerating Confusion Matrix...")
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Podium', 'Podium'])
        fig, ax = plt.subplots(figsize=(8, 6))
        disp.plot(cmap=plt.cm.Blues, ax=ax)
        plt.title('Confusion Matrix: F1 Podium Predictions')
        plt.tight_layout()
        plt.savefig('confusion_matrix_f1.png')
        print("Saved 'confusion_matrix_f1.png'")
        plt.show()

    def plot_feature_importance(self):
        print("\nGenerating Feature Importance Visualization...")
        # We must use self.best_pipeline now to get the importance from the tuned model
        feature_names = self.best_pipeline.named_steps['preprocessor'].get_feature_names_out()
        importances = self.best_pipeline.named_steps['classifier'].feature_importances_

        importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
        importance_df = importance_df.sort_values(by='Importance', ascending=True).tail(10)

        importance_df['Feature'] = importance_df['Feature'].str.replace('cat__TeamName_', 'Team: ')
        importance_df['Feature'] = importance_df['Feature'].str.replace('num__GridPosition', 'Grid Position')

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(importance_df['Feature'], importance_df['Importance'], color='forestgreen')
        plt.title('Top Factors for Predicting a Podium (Optimized)')
        plt.xlabel('Relative Importance')
        plt.tight_layout()
        plt.savefig('feature_importance_f1.png')
        print("Saved 'feature_importance_f1.png'")
        plt.show()


# ==========================================
# Main Execution Block
# ==========================================
if __name__ == "__main__":

    # Create an empty list to hold the dataframes for each year
    all_years_data = []
    years_to_fetch = [2023, 2024, 2025]

    # 1. Loop through the years and fetch data
    for current_year in years_to_fetch:
        print(f"\n========== FETCHING {current_year} SEASON ==========")
        fetcher = F1DataLoader(year=current_year)

        # We use num_races=24 because 2024 and 2025 have 24 scheduled races.
        # Your try/except block will safely skip any races that haven't happened yet!
        yearly_df = fetcher.fetch_season_data(num_races=24)

        # ADD A YEAR COLUMN: This is crucial so we know which year the data came from
        if not yearly_df.empty:
            yearly_df['Year'] = current_year
            all_years_data.append(yearly_df)

    # Combine all the yearly dataframes into one massive dataset
    raw_df = pd.concat(all_years_data, ignore_index=True)

    print("\n--- Multi-Season Dataset Overview ---")
    print(f"Total Rows: {raw_df.shape[0]}, Total Columns: {raw_df.shape[1]}")

    # SAFETY CHECK
    if raw_df.empty:
        print("ERROR: No data was fetched! Check internet connection or fastf1 cache.")
        exit()

    print(tabulate(raw_df.head(15), headers='keys', tablefmt='psql', showindex=False))

    # Save the combined multi-year dataset
    raw_df.to_excel('F1_data_collection_23_25.xlsx', index=False, engine='openpyxl')
    print("Data successfully saved to 'F1_data_collection_23_25.xlsx'")

    # 2. Preprocess Data
    cleaner = F1DataProcessor(raw_df)
    X, y = cleaner.clean_and_engineer_features()
    preprocessor_pipeline = cleaner.get_preprocessing_pipeline()

    # 3. Initialize Predictor
    predictor = F1PodiumPredictor(preprocessor_pipeline)

    # 4. Plot Imbalance
    predictor.plot_class_balance(y)

    # 5. Train with Grid Search and Evaluate
    X_test, y_test, y_pred = predictor.train_and_evaluate(X, y)

    # 6. Output analysis plots
    predictor.plot_visualizations(y_test, y_pred)
    predictor.plot_feature_importance()