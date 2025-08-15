import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pickle
import os
import shap 

from sklearn.metrics import precision_recall_fscore_support, classification_report
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectPercentile

"""

This script analyzes 2 different prediction scenarios:
1. CoC (Change-on-Change): Predicts CHANGE in partisan strength from CHANGES in attitudes/behaviors
2. CSoCS (Cross-Sectional-on-Cross-Sectional): Predicts ABSOLUTE partisan strength from STATIC attitudes/behaviors

SHAP plots are only generated for CoC and CSoCS scenarios.
High-confidence samples are extracted only for correctly predicted cases.
NOCV models are dummy classifiers (baseline) shown as red horizontal lines.
"""

f_path = 'w21w23/Data/'
plot_path = 'w21w23/Plots/'

def plot_model_comparisons(data_dict, file_name):
    """
    Create 1x4 grid comparison plots for F1 scores across different scenarios and pipelines.
    NOCV (baseline) is shown as a horizontal red line.
    """
    # Check if file already exists
    save_path = os.path.join(plot_path, file_name)
    if os.path.exists(save_path):
        print(f"Skipping plot creation - file already exists: {save_path}")
        # Still need to return key findings
        key_findings = {}
        for scenario in data_dict.keys():
            key_findings[scenario] = {
                'f1_macro': {
                    'best_score': 0,
                    'best_model': 'Unknown',
                    'mean': 0,
                    'std_half': 0
                }
            }
        return None, key_findings
    
    # Ensure plot directory exists
    os.makedirs(plot_path, exist_ok=True)
    
    # Remove NOCV from pipelines list since it's now a baseline
    pipelines = [
        'KAPPA',
        'F1',
        'PCA_KAPPA',
        'PCA_F1',
        'SP_KAPPA',
        'SP_F1',
        'PCA_SP_KAPPA',
        'PCA_SP_F1',
        'SP_PCA_KAPPA',
        'SP_PCA_F1'
    ]
   
    # Create figure with 1x4 grid
    fig, axes = plt.subplots(1, 4, figsize=(32, 6))
   
    # Define line styles (APA compliant)
    line_styles = {
        'Multinomial Logistic': {'linestyle': '-', 'marker': 'o', 'color': 'black', 'markersize': 4, 'label': 'Multinomial Logistic'},
        'Random Forest': {'linestyle': '--', 'marker': 's', 'color': 'black', 'markersize': 4, 'label': 'Random Forest'},
        'HistGradient Boosting': {'linestyle': ':', 'marker': '^', 'color': 'black', 'markersize': 4, 'label': 'HistGradient Boosting'},
        'Adaptive Boosting': {'linestyle': '-.', 'marker': 'D', 'color': 'black', 'markersize': 4, 'label': 'Adaptive Boosting'}
    }
   
    # Fixed y-axis range for F1
    y_range = (0.1, 0.6)
   
    # Process data
    dataframes = {}
    baseline_values = {}
    for scenario, scenario_data in data_dict.items():
        df_f1_full = pd.DataFrame(scenario_data['f1'], index=['NOCV'] + pipelines)
        
        # Extract NOCV (baseline) values
        baseline_values[scenario] = df_f1_full.loc['NOCV']
        
        # Remove NOCV row for regular plotting
        df_f1 = df_f1_full.drop('NOCV')
        dataframes[scenario] = {'f1': df_f1}
   
    key_findings = {}
   
    # Plot each scenario
    for col, (scenario, data) in enumerate(dataframes.items()):
        df_f1 = data['f1']
       
        # Calculate means and standard deviations
        f1_means = df_f1.mean(axis=1)
        f1_stds = df_f1.std(axis=1)
       
        x = np.arange(len(pipelines))
       
        # Plot F1 scores
        axes[col].fill_between(x, f1_means - f1_stds/2, f1_means + f1_stds/2,
                            color='gray', alpha=0.2, label='Mean ± Std/2')
        axes[col].plot(x, f1_means, color='gray', linewidth=1, linestyle='--', label='Mean')
       
        # Plot baseline (NOCV) as horizontal lines for each model
        for model in line_styles.keys():
            if model in baseline_values[scenario]:
                baseline_val = baseline_values[scenario][model]
                axes[col].axhline(y=baseline_val, color='red', linestyle=':', 
                                alpha=0.7, linewidth=1.5)
        
        # Add single baseline label
        axes[col].axhline(y=0, color='red', linestyle=':', alpha=0, label='Baseline (Dummy Classifier)')
       
        for model, style in line_styles.items():
            if model in df_f1.columns:
                axes[col].plot(x, df_f1[model], **style)
       
        # Find and annotate best F1 score
        max_f1 = df_f1.max().max()
        max_f1_col = df_f1.max().idxmax()
        max_f1_idx = df_f1[max_f1_col].idxmax()
        max_f1_index = df_f1.index.get_loc(max_f1_idx)
        axes[col].plot(max_f1_index, max_f1, 'ro', markersize=6)
        axes[col].annotate(f'Best Score: {max_f1:.4f}\n({max_f1_col})',
                        xy=(max_f1_index, max_f1),
                        xytext=(0, 10),
                        textcoords='offset points',
                        ha='center',
                        va='bottom')
       
        # Customize plots
        ax = axes[col]
        ax.set_xticks(x)
        ax.set_xticklabels(pipelines, rotation=45, ha='right')
        ax.grid(True, linestyle='--', alpha=0.5)
       
        # Set fixed y-axis limits
        ax.set_ylim(y_range)
       
        # Add title for each subplot
        ax.set_title(f'{scenario}', pad=20)
       
        # Only add legend for the last column
        if col == 3:
            ax.legend(bbox_to_anchor=(1.02, 0.5), loc='center left')
       
        # Add y-axis label only for first column
        if col == 0:
            ax.set_ylabel('F1 Macro Score', fontsize=12)
       
        # Store key findings
        key_findings[scenario] = {
            'f1_macro': {
                'best_score': max_f1,
                'best_model': max_f1_col,
                'mean': f1_means.mean(),
                'std_half': f1_stds.mean()/2
            }
        }
   
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
   
    print(f"Plot saved to: {save_path}")
    return None, key_findings

def eva(model, X_test, y_test, sample_weight=None):
    y_test_pred = pd.Series(model.predict(X_test), index=X_test.index)
    y_test_pred_proba = pd.DataFrame(
        model.predict_proba(X_test), 
        index=X_test.index,
        columns=model.classes_
    )

    precision, recall, f1, support = precision_recall_fscore_support(y_test, 
                                                         y_test_pred, 
                                                         average='macro',
                                                         sample_weight=sample_weight,
                                                         zero_division = 0)
    
    class_report = classification_report(y_test, y_test_pred, sample_weight=sample_weight, zero_division = 1)

    return {
        'overall_f1': f1,
        'overall_precision': precision,
        'overall_recall': recall,
        'classification_report': class_report,
        'y_pred': y_test_pred,
        'y_pred_proba': y_test_pred_proba
    }
    
def extract_perf(model_dir, eva_function, X_test, y_test, postfix=None):
    MODEL_VARIATIONS = [
        'NOCV', 'KAPPA', 'F1', 'PCA_KAPPA', 'PCA_F1', 'SP_KAPPA', 'SP_F1',
        'PCA_SP_KAPPA', 'PCA_SP_F1', 'SP_PCA_KAPPA', 'SP_PCA_F1'
    ]
    
    MODEL_MAPPING = {
        'LG': 'Multinomial Logistic',
        'RF': 'Random Forest',
        'HGB': 'HistGradient Boosting',
        'ADA': 'Adaptive Boosting'
    }
    
    KNOWN_POSTFIXES = ['_1DV2DV']
    
    data_f1 = {model: [None] * 11 for model in MODEL_MAPPING.values()}
    model_dict = {model: [None] * 11 for model in MODEL_MAPPING.values()}
    
    original_dir = os.getcwd()
    os.chdir(model_dir)
    
    try:
        model_files = [f for f in os.listdir() if f.endswith('.pkl')]
        
        if postfix is None:
            model_files = [f for f in model_files if not any(f.endswith(p + '.pkl') for p in KNOWN_POSTFIXES)]
        else:
            model_files = [f for f in model_files if f.endswith(postfix + '.pkl')]
        
        for model_file in model_files:
            model_prefix = model_file[:3] if model_file.startswith(('HGB', 'ADA')) else model_file[:2]
            print(model_file)
            
            if model_prefix in MODEL_MAPPING:
                base_name = model_file.replace(postfix, '') if postfix else model_file
                variation = base_name[len(model_prefix)+1:].replace('.pkl', '')
                
                if variation not in MODEL_VARIATIONS:
                    continue
                    
                print(f"\nProcessing: {model_file}")
                with open(model_file, 'rb') as f:
                    model = pickle.load(f)
                results = eva_function(model, X_test, y_test)
                
                index = MODEL_VARIATIONS.index(variation)
                model_name = MODEL_MAPPING[model_prefix]
                data_f1[model_name][index] = results['overall_f1']
                model_dict[model_name][index] = model
    
    finally:
        os.chdir(original_dir)
    
    print(f"\nResults for models{' with postfix ' + postfix if postfix else ' without postfix'}:")
    print("\nF1 Scores:")
    for model, scores in data_f1.items():
        print(f"{model}: {scores}")
    
    return data_f1, model_dict

def find_best_non_pca_model(f1_scores, model_dict, pipeline_variations):
    """Find the best performing model that doesn't include PCA in its pipeline."""
    # Define which variations include PCA
    pca_variations = ['PCA_KAPPA', 'PCA_F1', 'PCA_SP_KAPPA', 'PCA_SP_F1', 'SP_PCA_KAPPA', 'SP_PCA_F1']
    
    best_f1 = -1
    best_model = None
    best_model_name = None
    best_pipeline = None
    
    # First, try to find best model without PCA (excluding NOCV)
    for model_name, scores in f1_scores.items():
        for i, score in enumerate(scores):
            if score is not None and i < len(pipeline_variations):
                pipeline = pipeline_variations[i]
                # Skip NOCV (baseline) and PCA pipelines
                if pipeline != 'NOCV' and pipeline not in pca_variations and score > best_f1:
                    best_f1 = score
                    best_model = model_dict[model_name][i]
                    best_model_name = model_name
                    best_pipeline = pipeline
    
    # If no non-PCA model found, fall back to best overall (excluding NOCV)
    if best_model is None:
        print("Warning: All models contain PCA, using best overall model")
        for model_name, scores in f1_scores.items():
            for i, score in enumerate(scores):
                if score is not None and i > 0:  # Skip NOCV at index 0
                    pipeline = pipeline_variations[i] if i < len(pipeline_variations) else f'Pipeline {i}'
                    if score > best_f1:
                        best_f1 = score
                        best_model = model_dict[model_name][i]
                        best_model_name = model_name
                        best_pipeline = pipeline
    
    return best_model, best_model_name, best_pipeline, best_f1

def analyze_shap_values_simple(model, model_name, pipeline_name, f1_score, X_test, y_test, n_top_features=5, scenario_name="", skip_plot=False, class_labels=None):
    """Simplified SHAP analysis focusing on original features only."""
    
    print(f"\n{'='*60}")
    print(f"SHAP Analysis for {scenario_name}")
    print(f"Model: {model_name} - {pipeline_name} (F1 Score: {f1_score:.4f})")
    print(f"{'='*60}")
    
    if model is None:
        print("No valid model found!")
        return None
    
    # Check if plot already exists
    safe_scenario_name = scenario_name.replace(' ', '_').replace(':', '')
    plot_file = f'{plot_path}shap_{safe_scenario_name}.png'
    if os.path.exists(plot_file) and not skip_plot:
        print(f"SHAP plot already exists: {plot_file}")
        skip_plot = True
    
    # Prepare data for SHAP
    X_for_shap = X_test.copy()
    feature_names = X_test.columns.tolist()
    final_estimator = model
    
    # Handle pipeline models
    if hasattr(model, 'steps'):
        print("\nPipeline steps:")
        for step_name, transformer in model.steps:
            print(f"  - {step_name}: {type(transformer).__name__}")
        
        for step_name, transformer in model.steps[:-1]:
            if isinstance(transformer, SelectPercentile):
                X_for_shap = pd.DataFrame(
                    transformer.transform(X_for_shap),
                    index=X_for_shap.index
                )
                selected_mask = transformer.get_support()
                selected_features = [feat for feat, selected in zip(feature_names, selected_mask) if selected]
                feature_names = selected_features
                print(f"  SelectPercentile kept {len(selected_features)} features")
            else:
                X_for_shap = transformer.transform(X_for_shap)
        
        final_estimator = model.steps[-1][1]
    
    # Get classes
    if hasattr(final_estimator, 'classes_'):
        classes = final_estimator.classes_
    elif y_test is not None:
        classes = np.unique(y_test)
    else:
        classes = np.arange(5)
    
    print(f"\nClasses: {classes}")
    print(f"Number of features for SHAP: {X_for_shap.shape[1]}")
    
    # Calculate SHAP values
    try:
        if model_name in ['Random Forest', 'HistGradient Boosting']:
            explainer = shap.TreeExplainer(final_estimator)
            shap_values = explainer.shap_values(X_for_shap)
        else:
            background_size = min(50, X_for_shap.shape[0])
            background_indices = np.random.choice(X_for_shap.shape[0], background_size, replace=False)
            if isinstance(X_for_shap, pd.DataFrame):
                background = X_for_shap.iloc[background_indices]
            else:
                background = X_for_shap[background_indices]
            
            explainer = shap.KernelExplainer(final_estimator.predict_proba, background)
            shap_values = explainer.shap_values(X_for_shap, nsamples=50)
    except Exception as e:
        print(f"Error calculating SHAP values: {str(e)}")
        return None
    
    # Handle different SHAP value formats
    if isinstance(shap_values, list):
        shap_values = [np.array(sv) for sv in shap_values]
    else:
        shap_array = np.array(shap_values)
        if shap_array.ndim == 3:
            shap_values = [shap_array[:, :, i] for i in range(shap_array.shape[2])]
        else:
            shap_values = [shap_array]
    
    # Create visualization (skip if requested or file exists)
    all_top_features = {}
    
    # Always calculate top features for summary
    for class_idx, class_label in enumerate(classes):
        if class_idx < len(shap_values):
            class_shap = np.array(shap_values[class_idx])
            if class_shap.ndim == 2 and class_shap.shape[1] == len(feature_names):
                mean_abs_shap = np.abs(class_shap).mean(axis=0)
                top_indices = np.argsort(mean_abs_shap)[-n_top_features:][::-1]
                all_top_features[class_label] = [
                    (feature_names[idx], float(mean_abs_shap[idx])) 
                    for idx in top_indices
                ]
    
    if not skip_plot:
        try:
            os.makedirs(plot_path, exist_ok=True)
            
            n_classes = len(classes)
            fig, axes = plt.subplots(n_classes, 1, figsize=(12, 3*n_classes + 1))
            if n_classes == 1:
                axes = [axes]
            
            fig.suptitle(f'{scenario_name}: Top {n_top_features} Features by SHAP Values\n{model_name} - {pipeline_name} (F1: {f1_score:.4f})', 
                         fontsize=14, y=0.98)
            
            for class_idx, (ax, class_label) in enumerate(zip(axes, classes)):
                if class_idx < len(shap_values):
                    class_shap = np.array(shap_values[class_idx])
                else:
                    continue
                
                if class_shap.ndim != 2 or class_shap.shape[1] != len(feature_names):
                    continue
                
                mean_abs_shap = np.abs(class_shap).mean(axis=0)
                top_indices = np.argsort(mean_abs_shap)[-n_top_features:][::-1]
                
                shap_data = [class_shap[:, idx] for idx in top_indices]
                top_feature_names = [feature_names[idx] for idx in top_indices]
                
                bp = ax.boxplot(shap_data, vert=False, patch_artist=True,
                               showmeans=True, meanline=True)
                
                colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#DDA0DD']
                for patch, color in zip(bp['boxes'], colors):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)
                
                ax.set_yticklabels(top_feature_names)
                ax.set_xlabel('SHAP Value')
                
                if class_labels and class_label in class_labels:
                    title = f'Class {class_label}: {class_labels[class_label]}'
                else:
                    title = f'Class {class_label}'
                ax.set_title(title)
                
                ax.grid(True, linestyle='--', alpha=0.3)
                ax.axvline(x=0, color='red', linestyle='--', alpha=0.5)
                
                for i, (feature, importance) in enumerate(zip(top_feature_names, [mean_abs_shap[idx] for idx in top_indices])):
                    ax.text(ax.get_xlim()[1], i+1, f'{importance:.3f}', 
                           va='center', ha='right', fontsize=9, color='gray')
            
            footnote_text = ("How to interpret: Each box shows the distribution of SHAP values for a feature across all samples. "
                           "Features are ranked by mean absolute SHAP value (shown on right). "
                           "Positive SHAP values (right of red line) push predictions toward this class; "
                           "negative values push away. Wider boxes indicate more variable feature importance across samples.")
            
            plt.figtext(0.5, 0.01, footnote_text, wrap=True, ha='center', fontsize=9, 
                       style='italic', bbox=dict(boxstyle='round,pad=0.5', facecolor='wheat', alpha=0.3))
            
            plt.tight_layout()
            plt.subplots_adjust(bottom=0.08)
            
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            print(f"\nPlot saved to: {plot_file}")
            plt.close()
            
        except Exception as e:
            print(f"\nWarning: Could not create visualization due to: {str(e)}")
    
    # Always print summary
    print("\nTop Features Summary by Class:")
    for class_label, features in all_top_features.items():
        label_desc = class_labels[class_label] if class_labels and class_label in class_labels else f"Class {class_label}"
        print(f"\n{label_desc}:")
        for i, (feat, imp) in enumerate(features, 1):
            print(f"  {i}. {feat:<30} (SHAP: {imp:.4f})")
    
    return {
        'model': model,
        'model_name': model_name,
        'pipeline': pipeline_name,
        'f1_score': f1_score,
        'shap_values': shap_values,
        'feature_names': feature_names,
        'classes': classes,
        'top_features': all_top_features
    }

def process_all_scenarios():
    """Process all 4 prediction scenarios."""
    
    scenarios = {
        'CoC': {
            'name': 'Change-on-Change (CoC)',
            'plot_name': 'Change-on-Change',
            'X_train_file': 'X_train_RE.csv',
            'X_test_file': 'X_test_RE.csv',
            'y_train_file': 'y_train.csv',
            'y_test_file': 'y_test.csv',
            'postfix': None,
            'clean_rare': False,
            'analyze_shap': True,
            'class_labels': {
                -2: 'Extreme Weakening',
                -1: 'Moderate Weakening',
                0: 'No Change',
                1: 'Moderate Strengthening',
                2: 'Extreme Strengthening'
            }
        },
        'CSoCS': {
            'name': 'Cross-Sectional-on-Cross-Sectional (CSoCS)',
            'plot_name': 'Cross-sectional-on-Cross-sectional',
            'X_train_file': 'X_train_w7.csv',
            'X_test_file': 'X_test_w7.csv',
            'y_train_file': 'y_train_w9.csv',
            'y_test_file': 'y_test_w9.csv',
            'postfix': '_1DV2DV',
            'clean_rare': False,
            'analyze_shap': True,
            'class_labels': {
                0: 'Weak Partisan',
                1: 'Moderate Partisan',
                2: 'Strong Partisan'
            }
        }
    }
    
    pipeline_variations = [
        'NOCV', 'KAPPA', 'F1', 'PCA_KAPPA', 'PCA_F1', 'SP_KAPPA', 'SP_F1',
        'PCA_SP_KAPPA', 'PCA_SP_F1', 'SP_PCA_KAPPA', 'SP_PCA_F1'
    ]
    
    all_results = {}
    all_f1_scores = {}
    
    # First pass: Extract performance for all scenarios
    print("="*70)
    print("PHASE 1: Extracting Model Performance for All Scenarios")
    print("="*70)
    
    for scenario_key, scenario_config in scenarios.items():
        print(f"\nProcessing: {scenario_config['name']}")
        
        # Load data
        X_train = pd.read_csv(f'{f_path}{scenario_config["X_train_file"]}')
        X_test = pd.read_csv(f'{f_path}{scenario_config["X_test_file"]}')
        y_train = pd.read_csv(f'{f_path}{scenario_config["y_train_file"]}')['PartyIdStrength']
        y_test = pd.read_csv(f'{f_path}{scenario_config["y_test_file"]}')['PartyIdStrength']
        
        # Clean rare features if needed (for CSoC)
        if scenario_config['clean_rare']:
            print("Cleaning rare and constant features...")
            constant_columns = []
            for column in X_train.columns:
                if X_train[column].nunique() == 1:
                    constant_columns.append(column)
            
            rare_value_columns = []
            for column in X_train.columns:
                if column in constant_columns:
                    continue
                if X_train[column].nunique() == 2:
                    value_counts = X_train[column].value_counts()
                    if (value_counts < 5).any():
                        rare_value_columns.append(column)
            
            columns_to_remove = constant_columns + rare_value_columns
            print(f"Removing {len(columns_to_remove)} columns ({len(constant_columns)} constant, {len(rare_value_columns)} rare)")
            
            X_train = X_train.drop(columns=columns_to_remove)
            X_test = X_test.drop(columns=columns_to_remove)
        
        # Extract performance and models
        f1_scores, models = extract_perf(f_path, eva, X_test=X_test, y_test=y_test, postfix=scenario_config['postfix'])
        
        # Store for plotting
        all_f1_scores[scenario_config['plot_name']] = {'f1': f1_scores}
        
        # Store results for SHAP analysis (if needed)
        all_results[scenario_key] = {
            'config': scenario_config,
            'f1_scores': f1_scores,
            'models': models,
            'X_test': X_test,
            'y_test': y_test
        }
    
    # Create model comparison plot
    print("\n" + "="*70)
    print("Creating Model Performance Comparison Plot")
    print("="*70)
    
    fig, findings = plot_model_comparisons(
        data_dict=all_f1_scores,
        file_name='Combined_Model_Performance_W7W9.png'
    )
    
    # Second pass: SHAP analysis for selected scenarios only
    print("\n" + "="*70)
    print("PHASE 2: SHAP Analysis for Selected Scenarios")
    print("="*70)
    
    shap_results = {}
    
    for scenario_key, results in all_results.items():
        if results['config']['analyze_shap']:
            print(f"\n{'='*60}")
            print(f"Analyzing SHAP values for: {results['config']['name']}")
            print(f"{'='*60}")
            
            # Find best non-PCA model
            best_model, best_model_name, best_pipeline, best_f1 = find_best_non_pca_model(
                results['f1_scores'], results['models'], pipeline_variations
            )
            
            if best_model is not None:
                # Perform SHAP analysis
                shap_result = analyze_shap_values_simple(
                    best_model, best_model_name, best_pipeline, best_f1,
                    results['X_test'], results['y_test'], n_top_features=5, 
                    scenario_name=results['config']['name'],
                    skip_plot=False,
                    class_labels=results['config'].get('class_labels', None)
                )
                
                shap_results[scenario_key] = {
                    'config': results['config'],
                    'best_model_info': {
                        'model': best_model,
                        'name': best_model_name,
                        'pipeline': best_pipeline,
                        'f1': best_f1
                    },
                    'shap_results': shap_result,
                    'X_test': results['X_test'],
                    'y_test': results['y_test']
                }
            else:
                print(f"Warning: No valid model found for {results['config']['name']}")
        else:
            print(f"\nSkipping SHAP analysis for: {results['config']['name']}")
    
    return all_results, shap_results, findings


if __name__ == "__main__":
    
    # Process all scenarios
    all_results, shap_results, model_findings = process_all_scenarios()
 