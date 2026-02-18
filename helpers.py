# =========================================================
# helpers.py — Funções utilitárias (treino/validação/dataloaders)
# =========================================================
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from collections import Counter

# Dispositivo único para todo o módulo
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- Pesos de classe ----------
def compute_class_weights(train_df, class_to_id):
    """
    Devolve um tensor de pesos (num_classes,) inversamente proporcional
    à frequência das classes no conjunto de treino.
    Útil para datasets desbalanceados como UrbanSound8K.
    """
    y_ids = [class_to_id[c] for c in train_df['label'].tolist()]  # labels de texto -> id
    counts = Counter(y_ids)
    num_classes = len(class_to_id)
    total = sum(counts.values())
    # weight_c = total / (num_classes * count_c)
    weights = np.zeros(num_classes, dtype=np.float32)
    for c in range(num_classes):
        weights[c] = total / (num_classes * max(1, counts.get(c, 0)))
    return torch.tensor(weights, dtype=torch.float32, device=device)

# ---------- DataLoaders ----------
def make_loaders(
    train_df,
    val_df,
    class_to_id,
    dataset_class,            # ex.: MFCCDataset ou MelDataset
    batch_size=32,
    num_workers=0,
    target_frames=None,
    normalize_per_sample=True,
):
    """Cria DataLoaders de treino e validação a partir de dataframes."""
    train_ds = dataset_class(
        train_df, class_to_id,
        normalize_per_sample=normalize_per_sample,
        target_frames=target_frames
    )
    val_ds = dataset_class(
        val_df, class_to_id,
        normalize_per_sample=normalize_per_sample,
        target_frames=train_ds.target_frames  # garantir mesmo T
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    return train_loader, val_loader, train_ds

# ---------- Treino de uma época ----------
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss, running_correct, running_total = 0.0, 0, 0

    with tqdm(total=len(loader), desc="train", leave=False) as pbar:
        for batch in loader:
            x = batch['features'].to(device, non_blocking=True).float()
            y = batch['label'].to(device, non_blocking=True).long()

            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            preds = outputs.argmax(dim=1)
            running_correct += (preds == y).sum().item()
            running_total += y.size(0)
            pbar.update(1)

    epoch_loss = running_loss / max(1, len(loader))
    epoch_acc = running_correct / max(1, running_total)
    return epoch_loss, epoch_acc

# ---------- Avaliação ----------
@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    running_loss, running_correct, running_total = 0.0, 0, 0
    all_preds, all_targets = [], []

    for batch in loader:
        x = batch['features'].to(device, non_blocking=True).float()
        y = batch['label'].to(device, non_blocking=True).long()

        outputs = model(x)
        loss = criterion(outputs, y)

        running_loss += loss.item()
        preds = outputs.argmax(dim=1)
        running_correct += (preds == y).sum().item()
        running_total += y.size(0)

        all_preds.append(preds.cpu())
        all_targets.append(y.cpu())

    epoch_loss = running_loss / max(1, len(loader))
    epoch_acc  = running_correct / max(1, running_total)
    y_pred = torch.cat(all_preds).numpy()
    y_true = torch.cat(all_targets).numpy()
    return epoch_loss, epoch_acc, y_true, y_pred





def train_model(
    model,
    train_loader,
    val_loader,
    epochs=50,
    lr=1e-3,
    weight_decay=1e-4,
    class_weights=None,
    patience=10,
):
    """
    Treina o modelo e devolve:
      - history: dicionário com curvas de loss/acc
      - best_state: pesos do melhor modelo (menor val_loss)
      - last_preds, last_targets: previsões/targets da última validação
    """
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'lr': []}
    best_val_loss = float('inf')
    best_state = None
    epochs_no_improve = 0
    last_preds, last_targets = None, None

    early_stopped = False
    epoch_reached = 0

    for epoch in range(1, epochs + 1):
        epoch_reached = epoch

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc, y_true, y_pred = evaluate(model, val_loader, criterion)

        scheduler.step(val_loss)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(optimizer.param_groups[0]['lr'])

        # Early stopping (menor val_loss)
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                early_stopped = True
                last_preds, last_targets = y_pred, y_true
                break

        last_preds, last_targets = y_pred, y_true

    if early_stopped:
        print(f"Training stopped early at epoch {epoch_reached} "
            f"(best val_loss = {best_val_loss:.4f}).")
    else:
        print(f"Training completed up to epoch {epoch_reached} "
              f"(best val_loss = {best_val_loss:.4f}).")


    return history, best_state, last_preds, last_targets




# ---------- Métricas por classe (por fold ou global) ----------
def per_class_metrics(y_true, y_pred, num_classes):
    """
    Devolve dict com arrays (num_classes,) para precision, recall, f1 e suporte,
    e ainda micro/macro accuracy.
    Requer scikit-learn.
    """
    from sklearn.metrics import precision_recall_fscore_support, accuracy_score

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)), zero_division=0
    )
    macro_prec = np.mean(prec)
    macro_rec = np.mean(rec)
    macro_f1 = np.mean(f1)

    return {
        "accuracy": acc,
        "precision_per_class": prec,
        "recall_per_class": rec,
        "f1_per_class": f1,
        "support_per_class": support,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
    }


# ---------- Confusion matrix ----------
def compute_confusion_matrix(y_true, y_pred, num_classes):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    return cm



# ---------- Agregação entre folds ----------
def aggregate_per_class_metrics(metrics_list):
    """
    Recebe uma lista de dicts vindos de per_class_metrics (um por fold).
    Devolve as médias por classe e as médias macro das métricas.
    """
    # Empilhar por classe
    prec_stack = np.stack([m["precision_per_class"] for m in metrics_list], axis=0)
    rec_stack  = np.stack([m["recall_per_class"]    for m in metrics_list], axis=0)
    f1_stack   = np.stack([m["f1_per_class"]        for m in metrics_list], axis=0)

    avg_prec = prec_stack.mean(axis=0)
    avg_rec  = rec_stack.mean(axis=0)
    avg_f1   = f1_stack.mean(axis=0)

    avg_macro_prec = np.mean(avg_prec)
    avg_macro_rec  = np.mean(avg_rec)
    avg_macro_f1   = np.mean(avg_f1)

    return {
        "avg_precision_per_class": avg_prec,
        "avg_recall_per_class": avg_rec,
        "avg_f1_per_class": avg_f1,
        "avg_macro_precision": avg_macro_prec,
        "avg_macro_recall": avg_macro_rec,
        "avg_macro_f1": avg_macro_f1,
    }
