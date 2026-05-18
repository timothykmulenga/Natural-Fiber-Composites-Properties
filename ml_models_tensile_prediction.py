"""
Machine Learning Models for Tensile Strength and Modulus Prediction
Natural Fiber Composites Dataset

This module implements multiple regression models to predict:
- Tensile Strength (MPa)
- Tensile Modulus (GPa)

Models included:
- Linear Regression
- Ridge Regression
- Lasso Regression
- Random Forest
- Gradient Boosting
- Support Vector Regression (SVR)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import pickle
import warnings
warnings.filterwarnings('ignore')

# ==================== DATA LOADING & PREPROCESSING ====================

def load_and_prepare_data(csv_path='tensile.csv'):
    """Load and preprocess the tensile properties dataset."""
    df = pd.read_csv(csv_path)
    
    print("Dataset Overview:")
    print(f"Shape: {df.shape}")
    print(f"\nColumns: {df.columns.tolist()}")
    print(f"\nFirst few rows:\n{df.head()}")
    print(f"\nData types:\n{df.dtypes}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    
    # Encode categorical variables
    le_stacking = LabelEncoder()
    le_orientation = LabelEncoder()
    
    df['Stacking_Sequence_encoded'] = le_stacking.fit_transform(df['Stacking_Sequence'])
    df['Orientation_Code_encoded'] = le_orientation.fit_transform(df['Orientation_Code'].astype(str))
    
    # Feature selection for modeling
    feature_cols = [
        'Thickness_Tensile_mm',
        'Fibre_Weight_Fraction_pct',
        'Resin_Weight_Fraction_pct',
        'Density_g_cm3',
        'Void_Content_pct',
        'Stacking_Sequence_encoded',
        'Orientation_Code_encoded'
    ]
    
    X = df[feature_cols].values
    y_strength = df['Tensile_Strength_MPa'].values
    y_modulus = df['Tensile_Modulus_GPa'].values
    
    # Feature scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y_strength, y_modulus, scaler, feature_cols, df


# ==================== MODEL TRAINING ====================

class TensilePropertyPredictor:
    """Comprehensive ML-based predictor for tensile properties."""
    
    def __init__(self, X, y_strength, y_modulus, feature_cols):
        """Initialize the predictor with data."""
        self.X = X
        self.y_strength = y_strength
        self.y_modulus = y_modulus
        self.feature_cols = feature_cols
        self.models = {}
        self.results = {'strength': {}, 'modulus': {}}
        
    def train_models(self, test_size=0.2, random_state=42):
        """Train all regression models."""
        # Train-test split
        X_train, X_test, y_str_train, y_str_test = train_test_split(
            self.X, self.y_strength, test_size=test_size, random_state=random_state
        )
        _, _, y_mod_train, y_mod_test = train_test_split(
            self.X, self.y_modulus, test_size=test_size, random_state=random_state
        )
        
        # Define models
        model_dict = {
            'Linear Regression': LinearRegression(),
            'Ridge': Ridge(alpha=1.0),
            'Lasso': Lasso(alpha=0.1),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, max_depth=5),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42),
            'SVR': SVR(kernel='rbf', C=100, gamma=0.1)
        }
        
        print("\n" + "="*80)
        print("TRAINING MODELS FOR TENSILE STRENGTH PREDICTION")
        print("="*80)
        
        for name, model in model_dict.items():
            # Train
            model.fit(X_train, y_str_train)
            
            # Predict
            y_pred = model.predict(X_test)
            
            # Evaluate
            r2 = r2_score(y_str_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_str_test, y_pred))
            mae = mean_absolute_error(y_str_test, y_pred)
            
            # Cross-validation
            cv_scores = cross_val_score(model, self.X, self.y_strength, cv=5, scoring='r2')
            
            self.results['strength'][name] = {
                'model': model,
                'r2': r2,
                'rmse': rmse,
                'mae': mae,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std()
            }
            
            print(f"\n{name}:")
            print(f"  R² Score: {r2:.4f}")
            print(f"  RMSE: {rmse:.4f} MPa")
            print(f"  MAE: {mae:.4f} MPa")
            print(f"  Cross-Val R² (Mean±Std): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        print("\n" + "="*80)
        print("TRAINING MODELS FOR TENSILE MODULUS PREDICTION")
        print("="*80)
        
        for name, model in model_dict.items():
            # Train
            model.fit(X_train, y_mod_train)
            
            # Predict
            y_pred = model.predict(X_test)
            
            # Evaluate
            r2 = r2_score(y_mod_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_mod_test, y_pred))
            mae = mean_absolute_error(y_mod_test, y_pred)
            
            # Cross-validation
            cv_scores = cross_val_score(model, self.X, self.y_modulus, cv=5, scoring='r2')
            
            self.results['modulus'][name] = {
                'model': model,
                'r2': r2,
                'rmse': rmse,
                'mae': mae,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std()
            }
            
            print(f"\n{name}:")
            print(f"  R² Score: {r2:.4f}")
            print(f"  RMSE: {rmse:.4f} GPa")
            print(f"  MAE: {mae:.4f} GPa")
            print(f"  Cross-Val R² (Mean±Std): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    
    def get_feature_importance(self):
        """Extract feature importance from tree-based models."""
        print("\n" + "="*80)
        print("FEATURE IMPORTANCE ANALYSIS")
        print("="*80)
        
        # Random Forest for Strength
        rf_strength = self.results['strength']['Random Forest']['model']
        importance_strength = rf_strength.feature_importances_
        
        # Random Forest for Modulus
        rf_modulus = self.results['modulus']['Random Forest']['model']
        importance_modulus = rf_modulus.feature_importances_
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'Feature': self.feature_cols,
            'Strength Importance': importance_strength,
            'Modulus Importance': importance_modulus
        }).sort_values('Strength Importance', ascending=False)
        
        print("\nFeature Importance Scores:")
        print(importance_df.to_string(index=False))
        
        return importance_df
    
    def plot_results(self, output_dir='./'):
        """Generate visualization plots."""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('ML Model Performance Comparison', fontsize=16, fontweight='bold')
        
        # Strength predictions
        for idx, (name, results) in enumerate(self.results['strength'].items()):
            if idx < 3:
                ax = axes[0, idx % 3]
                y_pred = results['model'].predict(self.X)
                ax.scatter(self.y_strength, y_pred, alpha=0.6, edgecolors='k')
                ax.plot([self.y_strength.min(), self.y_strength.max()],
                       [self.y_strength.min(), self.y_strength.max()],
                       'r--', lw=2, label='Perfect Prediction')
                ax.set_xlabel('Actual Tensile Strength (MPa)')
                ax.set_ylabel('Predicted Tensile Strength (MPa)')
                ax.set_title(f'{name}\nR² = {results["r2"]:.4f}')
                ax.legend()
                ax.grid(True, alpha=0.3)
        
        # Modulus predictions
        for idx, (name, results) in enumerate(self.results['modulus'].items()):
            if idx < 3:
                ax = axes[1, idx % 3]
                y_pred = results['model'].predict(self.X)
                ax.scatter(self.y_modulus, y_pred, alpha=0.6, edgecolors='k', color='orange')
                ax.plot([self.y_modulus.min(), self.y_modulus.max()],
                       [self.y_modulus.min(), self.y_modulus.max()],
                       'r--', lw=2, label='Perfect Prediction')
                ax.set_xlabel('Actual Tensile Modulus (GPa)')
                ax.set_ylabel('Predicted Tensile Modulus (GPa)')
                ax.set_title(f'{name}\nR² = {results["r2"]:.4f}')
                ax.legend()
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}model_predictions.png', dpi=300, bbox_inches='tight')
        print(f"\nPlot saved to {output_dir}model_predictions.png")
        
        # Performance comparison
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        strength_r2 = [self.results['strength'][name]['r2'] for name in self.results['strength']]
        modulus_r2 = [self.results['modulus'][name]['r2'] for name in self.results['modulus']]
        model_names = list(self.results['strength'].keys())
        
        x = np.arange(len(model_names))
        width = 0.35
        
        ax1.bar(x - width/2, strength_r2, width, label='Strength', alpha=0.8)
        ax1.bar(x + width/2, modulus_r2, width, label='Modulus', alpha=0.8)
        ax1.set_xlabel('Model')
        ax1.set_ylabel('R² Score')
        ax1.set_title('Model Performance Comparison (R² Score)')
        ax1.set_xticks(x)
        ax1.set_xticklabels(model_names, rotation=45, ha='right')
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis='y')
        
        # RMSE comparison
        strength_rmse = [self.results['strength'][name]['rmse'] for name in self.results['strength']]
        modulus_rmse = [self.results['modulus'][name]['rmse'] for name in self.results['modulus']]
        
        ax2.bar(x - width/2, strength_rmse, width, label='Strength (MPa)', alpha=0.8)
        ax2.bar(x + width/2, modulus_rmse, width, label='Modulus (GPa)', alpha=0.8)
        ax2.set_xlabel('Model')
        ax2.set_ylabel('RMSE')
        ax2.set_title('Model Error Comparison (RMSE)')
        ax2.set_xticks(x)
        ax2.set_xticklabels(model_names, rotation=45, ha='right')
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}model_comparison.png', dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to {output_dir}model_comparison.png")
    
    def save_models(self, output_dir='./'):
        """Save trained models."""
        for property_type in ['strength', 'modulus']:
            for name, results in self.results[property_type].items():
                filename = f"{output_dir}{property_type}_{name.replace(' ', '_')}.pkl"
                with open(filename, 'wb') as f:
                    pickle.dump(results['model'], f)
                print(f"Saved: {filename}")


# ==================== MAIN EXECUTION ====================

if __name__ == '__main__':
    # Load data
    X, y_strength, y_modulus, scaler, feature_cols, df = load_and_prepare_data('tensile.csv')
    
    # Initialize predictor
    predictor = TensilePropertyPredictor(X, y_strength, y_modulus, feature_cols)
    
    # Train models
    predictor.train_models()
    
    # Feature importance
    importance_df = predictor.get_feature_importance()
    
    # Visualize results
    predictor.plot_results()
    
    # Save models
    predictor.save_models()
    
    print("\n" + "="*80)
    print("MODEL TRAINING COMPLETE")
    print("="*80)
