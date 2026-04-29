import numpy as np
import torch
import joblib
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from preprocessing.clean_csv import get_data
from preprocessing.pipeline import build_window_dataset
from models_face.lstm import LSTMClassifier

# Set seeds for reproducibility
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

set_seed(42)

def load_and_prepare_data():
    """Load data and create test set (same split for all models)"""
    sequences, labels, _ = get_data()
    labels = np.array(labels)
    
    # Split by video (same as before)
    idx = np.arange(len(sequences))
    train_idx, test_idx = train_test_split(
        idx,
        test_size=0.2,
        stratify=labels,
        random_state=42
    )
    
    train_seqs = [sequences[i] for i in train_idx]
    test_seqs = [sequences[i] for i in test_idx]
    train_labels = labels[train_idx]
    test_labels = labels[test_idx]
    
    return train_seqs, test_seqs, train_labels, test_labels, test_idx

def get_logreg_predictions(test_seqs, test_labels):
    """Get predictions from Logistic Regression model"""
    from training.dataset_windows import create_windows
    
    # Load model
    logreg_pipeline = joblib.load("models/logreg.pkl")
    
    # Create windows for test sequences
    window_size = 50
    stride = 25
    
    X_test = []
    y_test = []
    video_predictions = []  # Store predictions per window for voting
    
    for seq, label in zip(test_seqs, test_labels):
        windows = create_windows(seq, window_size, stride)
        video_windows = []
        for w in windows:
            flattened = w.reshape(-1)
            X_test.append(flattened)
            y_test.append(label)
            video_windows.append(flattened)
        
        # Get predictions for this video's windows
        if video_windows:
            video_preds = logreg_pipeline.predict(np.array(video_windows))
            video_predictions.append(video_preds)
    
    X_test = np.array(X_test)
    y_test = np.array(y_test)
    
    # Get window-level predictions
    window_probs = logreg_pipeline.predict_proba(X_test)[:, 1]
    window_preds = logreg_pipeline.predict(X_test)
    
    # Get video-level predictions (majority vote)
    video_preds_final = []
    video_true_labels = []
    
    for i, (seq, true_label) in enumerate(zip(test_seqs, test_labels)):
        if i < len(video_predictions):
            video_pred = np.mean(video_predictions[i]) > 0.5
            video_preds_final.append(int(video_pred))
            video_true_labels.append(true_label)
    
    return {
        'window_preds': window_preds,
        'window_probs': window_probs,
        'window_true': y_test,
        'video_preds': np.array(video_preds_final),
        'video_true': np.array(video_true_labels)
    }

def get_lstm_predictions(test_seqs, test_labels):
    """Get predictions from LSTM model"""
    # Load scaler and model
    scaler = joblib.load("models/lstm_scaler.pkl")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    
    # Build windows for test data
    X_test, y_test, _ = build_window_dataset(
        test_seqs,
        test_labels,
        scaler=scaler,
        flatten=False
    )
    
    # Get input size
    input_size = X_test.shape[2]
    
    # Load model
    model = LSTMClassifier(input_size=input_size).to(device)
    model.load_state_dict(torch.load("models/lstm_model.pt", map_location=device))
    model.eval()
    
    # Get predictions
    all_probs = []
    batch_size = 32
    
    with torch.no_grad():
        for i in range(0, len(X_test), batch_size):
            batch = torch.tensor(X_test[i:i+batch_size], dtype=torch.float32).to(device)
            probs = torch.sigmoid(model(batch)).cpu().numpy()
            all_probs.extend(probs)
    
    all_probs = np.array(all_probs).flatten()
    all_preds = (all_probs > 0.5).astype(int)
    
    # Get video-level predictions (by aggregating windows per video)
    video_preds = []
    video_true = []
    start_idx = 0
    
    for seq, true_label in zip(test_seqs, test_labels):
        # Count windows for this sequence
        from training.dataset_windows import create_windows
        n_windows = len(create_windows(seq, 50, 25))
        end_idx = start_idx + n_windows
        
        if n_windows > 0:
            video_prob = np.mean(all_probs[start_idx:end_idx])
            video_pred = int(video_prob > 0.5)
            video_preds.append(video_pred)
            video_true.append(true_label)
        
        start_idx = end_idx
    
    return {
        'window_preds': all_preds,
        'window_probs': all_probs,
        'window_true': y_test,
        'video_preds': np.array(video_preds),
        'video_true': np.array(video_true)
    }

def get_random_baseline(test_labels, strategy='uniform'):
    """Get random baseline predictions"""
    dummy = DummyClassifier(strategy=strategy, random_state=42)
    dummy.fit(np.zeros((len(test_labels), 1)), test_labels)
    preds = dummy.predict(np.zeros((len(test_labels), 1)))
    probs = dummy.predict_proba(np.zeros((len(test_labels), 1)))[:, 1]
    return preds, probs

def plot_confusion_matrix(cm, labels, title, save_path=None):
    """Plot confusion matrix"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def print_comparison_report(logreg_results, lstm_results, random_preds, random_probs, test_labels):
    """Print comprehensive comparison report"""
    
    print("="*80)
    print("MODEL COMPARISON REPORT")
    print("="*80)
    
    # Video-level metrics (most important for real-world application)
    print("\n" + "="*80)
    print("VIDEO-LEVEL CLASSIFICATION (Majority Vote over Windows)")
    print("="*80)
    
    models_video = {
        'Logistic Regression': logreg_results['video_preds'],
        'LSTM': lstm_results['video_preds'],
        'Random Baseline': random_preds
    }
    
    for model_name, preds in models_video.items():
        print(f"\n{model_name}:")
        print("-" * 40)
        print(classification_report(test_labels, preds, target_names=['Class 0', 'Class 1']))
        
        # Confusion matrix
        cm = confusion_matrix(test_labels, preds)
        print(f"\nConfusion Matrix:")
        print(cm)
        
        # Additional metrics
        acc = accuracy_score(test_labels, preds)
        f1 = f1_score(test_labels, preds)
        print(f"\nAccuracy: {acc:.4f}")
        print(f"F1-Score: {f1:.4f}")
        
   #     Plot confusion matrix
        plot_confusion_matrix(cm, ['Class 0', 'Class 1'], 
                            f'Confusion Matrix - {model_name} (Video Level)',
                            f'confusion_matrix_{model_name.lower().replace(" ", "_")}_video.png')
    
    # Window-level metrics (for understanding per-frame performance)
    print("\n" + "="*80)
    print("WINDOW-LEVEL CLASSIFICATION (Per Window)")
    print("="*80)
    
    models_window = {
        'Logistic Regression': (logreg_results['window_preds'], logreg_results['window_probs']),
        'LSTM': (lstm_results['window_preds'], lstm_results['window_probs'])
    }
    
    for model_name, (preds, probs) in models_window.items():
        print(f"\n{model_name}:")
        print("-" * 40)
        print(classification_report(logreg_results['window_true'], preds, 
                                  target_names=['Class 0', 'Class 1']))
        
        # Confusion matrix
        cm = confusion_matrix(logreg_results['window_true'], preds)
        print(f"\nConfusion Matrix:")
        print(cm)
        
        # ROC-AUC
        auc = roc_auc_score(logreg_results['window_true'], probs)
        print(f"\nROC-AUC: {auc:.4f}")
        
        # Plot confusion matrix
        plot_confusion_matrix(cm, ['Class 0', 'Class 1'], 
                            f'Confusion Matrix - {model_name} (Window Level)',
                            f'confusion_matrix_{model_name.lower().replace(" ", "_")}_window.png')
    
    # Summary table
    print("\n" + "="*80)
    print("SUMMARY TABLE - VIDEO LEVEL METRICS")
    print("="*80)
    
    print(f"{'Model':<25} {'Accuracy':<12} {'F1-Score':<12} {'Precision (Class1)':<20} {'Recall (Class1)':<15}")
    print("-"*85)
    
    for model_name, preds in models_video.items():
        acc = accuracy_score(test_labels, preds)
        f1 = f1_score(test_labels, preds)
        report = classification_report(test_labels, preds, output_dict=True)
        precision = report['1']['precision']
        recall = report['1']['recall']
        
        print(f"{model_name:<25} {acc:<12.4f} {f1:<12.4f} {precision:<20.4f} {recall:<15.4f}")

def main():
    print("Loading data...")
    train_seqs, test_seqs, train_labels, test_labels, test_idx = load_and_prepare_data()
    
    print(f"Test set size: {len(test_seqs)} videos")
    print(f"Test labels distribution: {np.bincount(test_labels)}")
    
    print("\nGetting Logistic Regression predictions...")
    logreg_results = get_logreg_predictions(test_seqs, test_labels)
    
    print("\nGetting LSTM predictions...")
    lstm_results = get_lstm_predictions(test_seqs, test_labels)
    
    print("\nGenerating Random Baseline...")
    random_preds, random_probs = get_random_baseline(test_labels, strategy='uniform')
    
    print("\n" + "="*80)
    print_comparison_report(logreg_results, lstm_results, random_preds, random_probs, test_labels)
    
    # Additional analysis: Compare which videos each model gets wrong
    print("\n" + "="*80)
    print("ERROR ANALYSIS - Which videos are misclassified?")
    print("="*80)
    
    logreg_wrong = (logreg_results['video_preds'] != test_labels)
    lstm_wrong = (lstm_results['video_preds'] != test_labels)
    both_wrong = logreg_wrong & lstm_wrong
    logreg_only_wrong = logreg_wrong & ~lstm_wrong
    lstm_only_wrong = lstm_wrong & ~logreg_wrong
    
    print(f"\nLogReg only wrong: {np.sum(logreg_only_wrong)} videos")
    print(f"LSTM only wrong: {np.sum(lstm_only_wrong)} videos")
    print(f"Both wrong: {np.sum(both_wrong)} videos")
    print(f"Both correct: {np.sum(~logreg_wrong & ~lstm_wrong)} videos")
    
    # Save all results
    results = {
        'logreg': logreg_results,
        'lstm': lstm_results,
        'random': {'preds': random_preds, 'probs': random_probs},
        'true_labels': test_labels
    }
    
    joblib.dump(results, "model_comparison_results.pkl")
    print("\n✅ Results saved to 'model_comparison_results.pkl'")

if __name__ == "__main__":
    main()