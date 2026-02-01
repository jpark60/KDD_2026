import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from utils_data import CustomDataset


def get_task_class_ranges(nb_cl_first, nb_cl, nb_groups):
    """Return list of np.array of class IDs per task"""
    ranges = []
    # Task 1
    ranges.append(np.arange(0, nb_cl_first))
    # Later tasks
    for g in range(nb_groups):
        start = nb_cl_first + g * nb_cl
        ranges.append(np.arange(start, start + nb_cl))
    return ranges


def eval_per_task(model, X_test, y_test, nb_cl_first, nb_cl, cur_iter, 
                  batch_size=256, end_class=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    results = []

    for task_id in range(cur_iter + 1):
        if task_id == 0:
            cls_range = np.arange(0, nb_cl_first)
        else:
            start = nb_cl_first + (task_id - 1) * nb_cl
            cls_range = np.arange(start, start + nb_cl)

        mask = np.isin(y_test, cls_range)
        if mask.sum() == 0:
            results.append(np.nan)
            continue

        X_task = X_test[mask]
        y_task = y_test[mask]
        
        test_dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(X_task), 
            torch.LongTensor(y_task)
        )
        test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False
        )

        correct = 0
        count = 0
        
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                
                # EmberTransformer returns (logits, features)
                logits, _ = model(xb)
                logits = logits[:, :end_class]
                probs = torch.softmax(logits, dim=1)
                pred = torch.argmax(probs, dim=1)

                correct += (pred == yb).sum().item()
                count += xb.size(0)

        results.append(correct / count)

    return results


def evaluate_model_performance(model, X_test, y_test, nb_cl_first, nb_cl, itera, end_class, print_task_acc=True):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    
    # Prepare test data
    mask_seen = y_test < end_class
    X_test_seen = X_test[mask_seen]
    y_test_seen = y_test[mask_seen]
    
    # Compute per-task accuracy
    acc_task_list = eval_per_task(model, X_test, y_test, nb_cl_first, nb_cl, itera,
                                  batch_size=256, end_class=end_class)
    
    # Print task accuracies only if requested
    if print_task_acc:
        print()
        for t_id, acc in enumerate(acc_task_list, 1):
            print(f"► Task {t_id} accuracy after Iter {itera+1}: {acc:.4f}")
    
    # Compute test accuracy 
    test_dataset = torch.utils.data.TensorDataset(
        torch.FloatTensor(X_test_seen), 
        torch.LongTensor(y_test_seen)
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=256, shuffle=False
    )
    
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            logits, _ = model(x_batch)
            logits = logits[:, :end_class]
            probs = torch.softmax(logits, dim=1)
            y_pred = torch.argmax(probs, dim=1)
            all_preds.extend(y_pred.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())
    accuracy = accuracy_score(all_labels, all_preds)
    print(f"Task {itera+1}, Overall Accuracy: {accuracy:.4f}")
    
    unique_preds, pred_counts = np.unique(all_preds, return_counts=True)
    unique_labels, label_counts = np.unique(all_labels, return_counts=True)
    
    # Compute macro F1 score
    if len(np.unique(all_labels)) > 1:
        f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    else:
        f1_macro = 0.0
    
    return {
        'task_accuracies': acc_task_list.copy(),
        'overall_accuracy': accuracy,
        'f1_macro': f1_macro,
        'unique_predictions': dict(zip(unique_preds, pred_counts)),
        'unique_labels': dict(zip(unique_labels, label_counts)),
    }


def print_results_summary(iteration_results, nb_groups):
    # print("\n" + "="*80)
    # print("FINAL RESULTS SUMMARY")
    # print("="*80)
    
    def find_iteration_results(itera_num):
        """Find before/after results for specific iteration"""
        before_result = None
        after_result = None
        
        for result in iteration_results:
            if result['iteration'] == itera_num:
                if result['phase'] == 'before_refinement':
                    before_result = result
                elif result['phase'] == 'after_refinement':
                    after_result = result
        
        return before_result, after_result
    
    # # Task 1 results
    # print("\n[Task 1 Performance]")
    # print("-" * 60)
    # for result in iteration_results:
    #     if result['iteration'] == 0 and result['phase'] == 'before_refinement':
    #         task1_acc = result['task_accuracies'][0]
    #         task1_f1 = result['f1_macro']
    #         print(f"Task 1 Accuracy: {task1_acc:.4f}")
    #         print(f"Task 1 F1-macro: {task1_f1:.4f}")
    #         break
    
    # Before/after refinement comparison
    # print("\n[Performance Change (Before → After Refinement)]")
    # print("-" * 60)
    
    # for itera_num in range(1, nb_groups + 1):
    #     before_result, after_result = find_iteration_results(itera_num)
    #     if before_result and after_result:
    #         print(f"\n▶ Iteration {itera_num+1}:")
            
    #         # Per-task accuracy comparison
    #         before_accs = before_result['task_accuracies']
    #         after_accs = after_result['task_accuracies']
            
    #         print(f"  [Per-Task Accuracy]")
    #         for task_idx in range(len(before_accs)):
    #             before_val = before_accs[task_idx]
    #             after_val = after_accs[task_idx]
    #             if not np.isnan(before_val) and not np.isnan(after_val):
    #                 improvement = after_val - before_val
    #                 print(f"    Task {task_idx + 1:2d}: {before_val:.4f} → {after_val:.4f} ({improvement:+.4f})")
    #             else:
    #                 print(f"    Task {task_idx + 1:2d}: N/A")
            
    #         # Overall accuracy comparison
    #         before_acc = before_result['overall_accuracy']
    #         after_acc = after_result['overall_accuracy']
    #         acc_improvement = after_acc - before_acc
    #         print(f"\n  [Overall Accuracy]")
    #         print(f"    Overall: {before_acc:.4f} → {after_acc:.4f} ({acc_improvement:+.4f})")
            
    #         # F1 score comparison
    #         before_f1 = before_result['f1_macro']
    #         after_f1 = after_result['f1_macro']
    #         f1_improvement = after_f1 - before_f1
    #         print(f"\n  [F1-macro Score]")
    #         print(f"    F1-macro: {before_f1:.4f} → {after_f1:.4f} ({f1_improvement:+.4f})")
    
    print("\n" + "="*60)
    
    # summary
    print("[Summary]")
    print("-" * 60)
    
    # Overall accuracy per iteration
    print("\n[Overall Accuracy per Iteration]")
    
    # Task 1
    task1_result = None
    for result in iteration_results:
        if result['iteration'] == 0 and result['phase'] == 'before_refinement':
            task1_result = result
            break
    if task1_result:
        print(f"  Task 1 (Iter 1): {task1_result['overall_accuracy']:.4f}")
    
    # Remaining iterations
    for itera_num in range(1, nb_groups + 1):
        before_result, after_result = find_iteration_results(itera_num)
        if after_result:
            print(f"  Task {itera_num+1} (Iter {itera_num+1}): {after_result['overall_accuracy']:.4f}")
        elif before_result:
            print(f"  Task {itera_num+1} (Iter {itera_num+1}): {before_result['overall_accuracy']:.4f}")
    
    print("="*80)