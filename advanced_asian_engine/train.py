import torch
import torch.nn as nn
import torch.optim as optim
import math
import copy
from advanced_asian_engine.config import DEVICE, Params

def train_dml_model(model, train_loader, val_loader):
    print(f"\n=== Initializing Stable High-Precision DML on {DEVICE} ===")
    
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=Params.LR_INIT, weight_decay=Params.WEIGHT_DECAY)
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6
    )

    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    best_model_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    patience_counter = 0
    patience_limit = 25  

    for epoch in range(Params.EPOCHS):
        model.train()
        epoch_loss = 0.0
        nan_detected = False

        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(DEVICE, non_blocking=True)
            batch_y = batch_y.to(DEVICE, non_blocking=True)
            
            target_price = batch_y[:, 0].unsqueeze(1)
            target_delta = batch_y[:, 1].unsqueeze(1)

            batch_X.requires_grad_(True)
            optimizer.zero_grad(set_to_none=True)
            
            outputs = model(batch_X)
            loss_price = criterion(outputs, target_price)
            
            grads = torch.autograd.grad(
                outputs=outputs, inputs=batch_X,
                grad_outputs=torch.ones_like(outputs),
                create_graph=True, retain_graph=True
            )[0]
            
            pred_delta = grads[:, 0].unsqueeze(1)
            loss_delta = criterion(pred_delta, target_delta)
            loss = loss_price + Params.ALPHA * loss_delta
            
            if torch.isnan(loss) or torch.isinf(loss):
                nan_detected = True
                break

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), Params.GRAD_CLIP)
            optimizer.step()
            
            epoch_loss += loss.item() * batch_X.size(0)
            
            batch_X.requires_grad_(False)
            del outputs, grads, pred_delta, loss_price, loss_delta, loss
            
        if nan_detected:
            print("\n[WARNING] Mathematical instability caught. Reverting to safest epoch and decaying LR.")
            model.load_state_dict(best_model_weights)
            optimizer.zero_grad(set_to_none=True)
            for g in optimizer.param_groups:
                g['lr'] *= 0.5
            continue
            
        model.eval()
        val_loss_total = 0.0
        
        for batch_X, batch_y in val_loader:
            batch_X = batch_X.to(DEVICE, non_blocking=True)
            batch_y = batch_y.to(DEVICE, non_blocking=True)
            
            val_target_price = batch_y[:, 0].unsqueeze(1)
            val_target_delta = batch_y[:, 1].unsqueeze(1)
            
            batch_X.requires_grad_(True)
            
            with torch.set_grad_enabled(True):
                val_outputs = model(batch_X)
                val_grads = torch.autograd.grad(
                    outputs=val_outputs, inputs=batch_X,
                    grad_outputs=torch.ones_like(val_outputs),
                    create_graph=False 
                )[0]
                
            v_pred_delta = val_grads[:, 0].unsqueeze(1)
            v_loss = criterion(val_outputs, val_target_price) + Params.ALPHA * criterion(v_pred_delta, val_target_delta)
            val_loss_total += v_loss.item() * batch_X.size(0)
            
            batch_X.requires_grad_(False)
            del val_outputs, val_grads, v_loss

        avg_train = epoch_loss / len(train_loader.dataset)
        avg_val = val_loss_total / len(val_loader.dataset)
        
        if math.isnan(avg_train) or math.isnan(avg_val):
            print("\n[WARNING] NaN in validation. Restoring safest weights.")
            model.load_state_dict(best_model_weights)
            optimizer.zero_grad(set_to_none=True)
            for g in optimizer.param_groups:
                g['lr'] *= 0.5
            continue

        train_losses.append(avg_train)
        val_losses.append(avg_val)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_model_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        scheduler.step(avg_val)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch [{epoch+1:3d}/{Params.EPOCHS}] | Train Loss: {avg_train:.4e} | Val Loss: {avg_val:.4e} | LR: {current_lr:.2e}")

        if patience_counter >= patience_limit:
            print(f"\nEarly Stopping triggered. Global minimum locked.")
            break

    model.load_state_dict(best_model_weights)
    model.to(DEVICE)
    print(f"Model successfully restored to Best Validation Loss: {best_val_loss:.4e}")
    return train_losses, val_losses