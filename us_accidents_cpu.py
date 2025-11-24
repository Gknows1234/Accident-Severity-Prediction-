"""
US Accidents ML Analysis - CPU Version
All models with interactive menu selection
Models: Decision Tree, Logistic Regression, SVM, Naive Bayes, LDA, KNN, Random Forest, Linear Regression, Ensemble
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor, VotingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error, r2_score

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (14, 8)

# Global variables
data_loaded = False
X_train = X_test = X_train_scaled = X_test_scaled = None
y_train_clf = y_test_clf = y_train_reg = y_test_reg = None
X = None
results = {'classification': {}, 'regression': {}}

def load_data():
    global data_loaded, X_train, X_test, X_train_scaled, X_test_scaled
    global y_train_clf, y_test_clf, y_train_reg, y_test_reg, X
    
    print("\n" + "="*80)
    print("LOADING DATA")
    print("="*80)
    
    try:
        df = pd.read_csv('US_Accidents_March23.csv')
        features = ['Temperature(F)', 'Humidity(%)', 'Pressure(in)', 'Visibility(mi)', 'Wind_Speed(mph)', 'Precipitation(in)', 'Severity']
        df = df[features].dropna()
        
        X = df.drop('Severity', axis=1)
        y_clf = df['Severity']
        y_reg = df['Severity'].astype(float)
        
        X_train, X_test, y_train_clf, y_test_clf = train_test_split(X, y_clf, test_size=0.2, random_state=42, stratify=y_clf)
        _, _, y_train_reg, y_test_reg = train_test_split(X, y_reg, test_size=0.2, random_state=42)
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        data_loaded = True
        print(f"[OK] Data loaded: {df.shape}")
        print(f"[OK] Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
        print(f"[OK] Features: {X.shape[1]}\n")
        return True
    except Exception as e:
        print(f"[ERROR] {e}\n")
        return False

def run_model(model_type):
    if not data_loaded:
        print("[ERROR] Please load data first!\n")
        return False
    
    try:
        if model_type == 'dt_clf':
            print("\n" + "="*80)
            print("DECISION TREE CLASSIFIER")
            print("="*80)
            t0 = time.time()
            model = DecisionTreeClassifier(max_depth=10, random_state=42)
            model.fit(X_train, y_train_clf)
            y_pred = model.predict(X_test)
            
            acc = accuracy_score(y_test_clf, y_pred)
            prec = precision_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            t_elapsed = time.time() - t0
            
            results['classification']['Decision Tree'] = {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1, 'time': t_elapsed}
            print(f"[OK] Time: {t_elapsed:.2f}s | Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}\n")
        
        elif model_type == 'lr_clf':
            print("\n" + "="*80)
            print("LOGISTIC REGRESSION")
            print("="*80)
            t0 = time.time()
            model = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
            model.fit(X_train_scaled, y_train_clf)
            y_pred = model.predict(X_test_scaled)
            
            acc = accuracy_score(y_test_clf, y_pred)
            prec = precision_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            t_elapsed = time.time() - t0
            
            results['classification']['Logistic Regression'] = {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1, 'time': t_elapsed}
            print(f"[OK] Time: {t_elapsed:.2f}s | Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}\n")
        
        elif model_type == 'svm':
            print("\n" + "="*80)
            print("SUPPORT VECTOR MACHINE (SVM)")
            print("="*80)
            t0 = time.time()
            model = SVC(kernel='rbf', random_state=42, n_jobs=-1)
            model.fit(X_train_scaled, y_train_clf)
            y_pred = model.predict(X_test_scaled)
            
            acc = accuracy_score(y_test_clf, y_pred)
            prec = precision_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            t_elapsed = time.time() - t0
            
            results['classification']['SVM'] = {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1, 'time': t_elapsed}
            print(f"[OK] Time: {t_elapsed:.2f}s | Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}\n")
        
        elif model_type == 'nb':
            print("\n" + "="*80)
            print("NAIVE BAYES")
            print("="*80)
            t0 = time.time()
            model = GaussianNB()
            model.fit(X_train_scaled, y_train_clf)
            y_pred = model.predict(X_test_scaled)
            
            acc = accuracy_score(y_test_clf, y_pred)
            prec = precision_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            t_elapsed = time.time() - t0
            
            results['classification']['Naive Bayes'] = {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1, 'time': t_elapsed}
            print(f"[OK] Time: {t_elapsed:.2f}s | Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}\n")
        
        elif model_type == 'lda':
            print("\n" + "="*80)
            print("LINEAR DISCRIMINANT ANALYSIS (LDA)")
            print("="*80)
            t0 = time.time()
            model = LDA(n_components=min(X_train_scaled.shape[1], len(np.unique(y_train_clf))-1))
            model.fit(X_train_scaled, y_train_clf)
            y_pred = model.predict(X_test_scaled)
            
            acc = accuracy_score(y_test_clf, y_pred)
            prec = precision_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            t_elapsed = time.time() - t0
            
            results['classification']['LDA'] = {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1, 'time': t_elapsed}
            print(f"[OK] Time: {t_elapsed:.2f}s | Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}\n")
        
        elif model_type == 'knn_clf':
            print("\n" + "="*80)
            print("K-NEAREST NEIGHBORS (KNN) - CLASSIFICATION")
            print("="*80)
            t0 = time.time()
            scores = []
            for k in range(3, 51, 2):
                knn = KNeighborsClassifier(n_neighbors=k)
                knn.fit(X_train_scaled, y_train_clf)
                scores.append(knn.score(X_test_scaled, y_test_clf))
            
            opt_k = list(range(3, 51, 2))[np.argmax(scores)]
            knn = KNeighborsClassifier(n_neighbors=opt_k)
            knn.fit(X_train_scaled, y_train_clf)
            y_pred = knn.predict(X_test_scaled)
            
            acc = accuracy_score(y_test_clf, y_pred)
            prec = precision_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            t_elapsed = time.time() - t0
            
            results['classification'][f'KNN (K={opt_k})'] = {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1, 'time': t_elapsed, 'k': opt_k, 'scores': scores}
            print(f"[OK] Optimal K: {opt_k} | Time: {t_elapsed:.2f}s | Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}\n")
        
        elif model_type == 'ensemble':
            print("\n" + "="*80)
            print("ENSEMBLE FUSION (VOTING CLASSIFIER)")
            print("="*80)
            t0 = time.time()
            
            lr = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
            nb = GaussianNB()
            lda = LDA(n_components=min(X_train_scaled.shape[1], len(np.unique(y_train_clf))-1))
            
            voting_clf = VotingClassifier(estimators=[('lr', lr), ('nb', nb), ('lda', lda)], voting='soft')
            voting_clf.fit(X_train_scaled, y_train_clf)
            y_pred = voting_clf.predict(X_test_scaled)
            
            acc = accuracy_score(y_test_clf, y_pred)
            prec = precision_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test_clf, y_pred, average='weighted', zero_division=0)
            t_elapsed = time.time() - t0
            
            results['classification']['Ensemble Fusion'] = {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1, 'time': t_elapsed}
            print(f"[OK] Time: {t_elapsed:.2f}s | Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}\n")
        
        elif model_type == 'dt_reg':
            print("\n" + "="*80)
            print("DECISION TREE REGRESSOR")
            print("="*80)
            t0 = time.time()
            model = DecisionTreeRegressor(max_depth=10, random_state=42)
            model.fit(X_train, y_train_reg)
            y_pred = model.predict(X_test)
            
            mse = mean_squared_error(y_test_reg, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test_reg, y_pred)
            t_elapsed = time.time() - t0
            
            results['regression']['Decision Tree'] = {'mse': mse, 'rmse': rmse, 'r2': r2, 'time': t_elapsed}
            print(f"[OK] Time: {t_elapsed:.2f}s | MSE: {mse:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f}\n")
        
        elif model_type == 'lr_reg':
            print("\n" + "="*80)
            print("LINEAR REGRESSION")
            print("="*80)
            t0 = time.time()
            model = LinearRegression()
            model.fit(X_train_scaled, y_train_reg)
            y_pred = model.predict(X_test_scaled)
            
            mse = mean_squared_error(y_test_reg, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test_reg, y_pred)
            t_elapsed = time.time() - t0
            
            results['regression']['Linear Regression'] = {'mse': mse, 'rmse': rmse, 'r2': r2, 'time': t_elapsed}
            print(f"[OK] Time: {t_elapsed:.2f}s | MSE: {mse:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f}\n")
        
        elif model_type == 'rf_reg':
            print("\n" + "="*80)
            print("RANDOM FOREST REGRESSOR")
            print("="*80)
            t0 = time.time()
            model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
            model.fit(X_train, y_train_reg)
            y_pred = model.predict(X_test)
            
            mse = mean_squared_error(y_test_reg, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test_reg, y_pred)
            t_elapsed = time.time() - t0
            
            results['regression']['Random Forest'] = {'mse': mse, 'rmse': rmse, 'r2': r2, 'time': t_elapsed}
            print(f"[OK] Time: {t_elapsed:.2f}s | MSE: {mse:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f}\n")
        
        elif model_type == 'knn_reg':
            print("\n" + "="*80)
            print("K-NEAREST NEIGHBORS (KNN) - REGRESSION")
            print("="*80)
            t0 = time.time()
            scores = []
            for k in range(3, 51, 2):
                knn = KNeighborsRegressor(n_neighbors=k)
                knn.fit(X_train_scaled, y_train_reg)
                scores.append(knn.score(X_test_scaled, y_test_reg))
            
            opt_k = list(range(3, 51, 2))[np.argmax(scores)]
            knn = KNeighborsRegressor(n_neighbors=opt_k)
            knn.fit(X_train_scaled, y_train_reg)
            y_pred = knn.predict(X_test_scaled)
            
            mse = mean_squared_error(y_test_reg, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test_reg, y_pred)
            t_elapsed = time.time() - t0
            
            results['regression'][f'KNN (K={opt_k})'] = {'mse': mse, 'rmse': rmse, 'r2': r2, 'time': t_elapsed, 'k': opt_k, 'scores': scores}
            print(f"[OK] Optimal K: {opt_k} | Time: {t_elapsed:.2f}s | MSE: {mse:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f}\n")
        
        return True
    except Exception as e:
        print(f"[ERROR] {e}\n")
        return False

def show_results():
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    
    if results['classification']:
        print("\nCLASSIFICATION MODELS:")
        print("-"*80)
        clf_df = pd.DataFrame({
            'Model': list(results['classification'].keys()),
            'Accuracy': [v['acc'] for v in results['classification'].values()],
            'Precision': [v['prec'] for v in results['classification'].values()],
            'Recall': [v['rec'] for v in results['classification'].values()],
            'F1-Score': [v['f1'] for v in results['classification'].values()],
            'Time (s)': [v['time'] for v in results['classification'].values()]
        })
        clf_df = clf_df.sort_values('Accuracy', ascending=False).reset_index(drop=True)
        print(clf_df.to_string(index=False))
    
    if results['regression']:
        print("\n\nREGRESSION MODELS:")
        print("-"*80)
        reg_df = pd.DataFrame({
            'Model': list(results['regression'].keys()),
            'MSE': [v['mse'] for v in results['regression'].values()],
            'RMSE': [v['rmse'] for v in results['regression'].values()],
            'R2 Score': [v['r2'] for v in results['regression'].values()],
            'Time (s)': [v['time'] for v in results['regression'].values()]
        })
        reg_df = reg_df.sort_values('R2 Score', ascending=False).reset_index(drop=True)
        print(reg_df.to_string(index=False))

def visualize_results():
    if not results['classification'] and not results['regression']:
        print("[ERROR] No models trained yet!\n")
        return
    
    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    if results['classification']:
        clf_df = pd.DataFrame({
            'Model': list(results['classification'].keys()),
            'Accuracy': [v['acc'] for v in results['classification'].values()],
            'Precision': [v['prec'] for v in results['classification'].values()],
            'F1-Score': [v['f1'] for v in results['classification'].values()]
        })
        
        x = np.arange(len(clf_df))
        width = 0.25
        axes[0, 0].bar(x - width, clf_df['Accuracy'], width, label='Accuracy')
        axes[0, 0].bar(x, clf_df['Precision'], width, label='Precision')
        axes[0, 0].bar(x + width, clf_df['F1-Score'], width, label='F1-Score')
        axes[0, 0].set_ylabel('Score')
        axes[0, 0].set_title('Classification Models Comparison')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(clf_df['Model'], rotation=45, ha='right')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    if results['regression']:
        reg_df = pd.DataFrame({
            'Model': list(results['regression'].keys()),
            'R2 Score': [v['r2'] for v in results['regression'].values()]
        })
        
        axes[0, 1].bar(reg_df['Model'], reg_df['R2 Score'], color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'][:len(reg_df)])
        axes[0, 1].set_ylabel('R2 Score')
        axes[0, 1].set_title('Regression Models Comparison (R2 Score)')
        axes[0, 1].set_xticklabels(reg_df['Model'], rotation=45, ha='right')
        axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # Training time
    all_models = list(results['classification'].keys()) + list(results['regression'].keys())
    all_times = [v['time'] for v in results['classification'].values()] + [v['time'] for v in results['regression'].values()]
    
    axes[1, 0].barh(all_models, all_times, color=plt.cm.viridis(np.linspace(0, 1, len(all_models))))
    axes[1, 0].set_xlabel('Training Time (s)')
    axes[1, 0].set_title('Training Time Comparison')
    axes[1, 0].grid(True, alpha=0.3, axis='x')
    
    axes[1, 1].axis('off')
    axes[1, 1].text(0.5, 0.5, 'Analysis Complete\nCPU Version', ha='center', va='center', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('us_accidents_analysis_cpu.png', dpi=300, bbox_inches='tight')
    print("[OK] Saved: us_accidents_analysis_cpu.png\n")
    plt.show()

def main():
    print("\n" + "="*80)
    print("US ACCIDENTS ML ANALYSIS - CPU VERSION")
    print("="*80)
    print("All Models with Interactive Menu\n")
    
    while True:
        print("\n" + "-"*80)
        print("MAIN MENU:")
        print("  1. Load Data")
        print("\n  CLASSIFICATION MODELS:")
        print("    2. Decision Tree Classifier")
        print("    3. Logistic Regression")
        print("    4. Support Vector Machine (SVM)")
        print("    5. Naive Bayes")
        print("    6. Linear Discriminant Analysis (LDA)")
        print("    7. K-Nearest Neighbors (KNN)")
        print("    8. Ensemble Fusion (Voting Classifier)")
        print("\n  REGRESSION MODELS:")
        print("    9. Decision Tree Regressor")
        print("    10. Linear Regression")
        print("    11. Random Forest Regressor")
        print("    12. K-Nearest Neighbors (KNN)")
        print("\n  UTILITIES:")
        print("    13. Run All Models")
        print("    14. Show Results Summary")
        print("    15. Generate Visualizations")
        print("    16. Exit")
        print("-"*80)
        
        choice = input("Enter choice (1-16): ").strip()
        
        if choice == '1':
            load_data()
        elif choice == '2':
            run_model('dt_clf')
        elif choice == '3':
            run_model('lr_clf')
        elif choice == '4':
            run_model('svm')
        elif choice == '5':
            run_model('nb')
        elif choice == '6':
            run_model('lda')
        elif choice == '7':
            run_model('knn_clf')
        elif choice == '8':
            run_model('ensemble')
        elif choice == '9':
            run_model('dt_reg')
        elif choice == '10':
            run_model('lr_reg')
        elif choice == '11':
            run_model('rf_reg')
        elif choice == '12':
            run_model('knn_reg')
        elif choice == '13':
            if not data_loaded:
                load_data()
            for model in ['dt_clf', 'lr_clf', 'svm', 'nb', 'lda', 'knn_clf', 'ensemble', 'dt_reg', 'lr_reg', 'rf_reg', 'knn_reg']:
                run_model(model)
        elif choice == '14':
            show_results()
        elif choice == '15':
            visualize_results()
        elif choice == '16':
            print("\n[OK] Thank you for using US Accidents ML Analysis!\n")
            break
        else:
            print("[ERROR] Invalid choice!\n")

if __name__ == "__main__":
    main()
