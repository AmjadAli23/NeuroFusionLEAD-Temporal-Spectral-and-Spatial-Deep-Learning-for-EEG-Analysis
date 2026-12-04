# # NeuroFusion-LEAD — Step-by-step Kaggle training, validation, testing & XAI
#
# **Dataset:** `/kaggle/input/datasets/amjadali2018/split-dataset` with pre-existing `Train`, `Validation`, and `Test` folders. **Do not split again.**
#
# **Important:** This is a *standalone proposed NeuroFusion-LEAD architecture*, not an exact reproduction of the official LEAD repository. It uses 12 Transformer layers plus spectral and spatial branches.
#
# Run cells **top to bottom**. Enable Kaggle GPU, attach your dataset, and use **Save Version** to retain checkpoints. The Test set is loaded only after validation-based checkpoint selection. Optional XAI runs at the end.
#
# The dataset comprises 48 independent subjects, so high accuracy on 10 test subjects has considerable statistical uncertainty. Outputs are research prototypes, not clinical diagnostics.

# ## Step 1: Overview
#
# Imports, paths, seeds, architecture settings. Output is saved automatically in `/kaggle/working/neurofusion_lead`; do not upload data there.

# NeuroFusion-LEAD: proposed stand-alone architecture, NOT the original LEAD repository.
# Train/validation use separate folders; test is evaluated only after checkpoint selection.
# Required: pip install torch numpy scipy scikit-learn pandas matplotlib mne
import os, json, random, copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix)

DATA_ROOT = Path('/kaggle/input/datasets/amjadali2018/split-dataset')
OUT_DIR = Path('/kaggle/working/neurofusion_lead')
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED, BATCH_SIZE, EPOCHS, PATIENCE = 41, 16, 100, 15
LR, WEIGHT_DECAY, SUBJECT_LOSS_WEIGHT = 1e-4, 1e-2, 0.05
D_MODEL, HEADS, LAYERS, D_FF = 128, 8, 12, 256
PATCH_LEN, STRIDE, DROPOUT = 50, 50, 0.2
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ## Step 2: Set random seeds
#
# Start with a fixed seed to make the run easier to reproduce.

# ---------- 1. Reproducibility ----------
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
print('Device:', DEVICE)

# ---------- 2. Dataset: float32 binary X=[N,100,19], y=[N,3] ----------

# ## Step 3: Define dataset reader
#
# Read `X.dat` as float32 `(N,100,19)` and `y.dat` as `(N,3)` = disease, subject ID, sampling rate.

class EEGDataset(Dataset):
    def __init__(self, root, split, mean=None, std=None):
        folder = Path(root) / split
        with open(folder / 'meta.json') as f:
            self.meta = json.load(f)
        n, t, c = (int(self.meta[k]) for k in ('N', 'T', 'C'))
        self.shape = (n, t, c)
        for filename, expected in [('X.dat', n*t*c*4), ('y.dat', n*3*4)]:
            actual = (folder / filename).stat().st_size
            if actual != expected:
                raise ValueError(f'{split}/{filename}: expected {expected} bytes, got {actual}')
        self.X = np.memmap(folder / 'X.dat', dtype=np.float32, mode='r', shape=(n,t,c))
        self.y = np.memmap(folder / 'y.dat', dtype=np.float32, mode='r', shape=(n,3))
        self.labels = np.asarray(self.y[:,0], dtype=np.int64)
        self.subjects = np.asarray(self.y[:,1], dtype=np.int64)
        self.rates = np.asarray(self.y[:,2], dtype=np.int64)
        if not np.isin(self.labels,[0,1]).all():
            raise ValueError(f'{split}: expected binary class IDs 0/1')
        if not np.isin(self.rates,[50,100]).all():
            raise ValueError(f'{split}: expected sampling rates 50/100 Hz')
        if not np.isfinite(self.X).all():
            raise ValueError(f'{split}: X has NaNs or infinities')
        self.mean, self.std = mean, std
        print(f'{split}: {self.shape}, subjects={len(np.unique(self.subjects))}, '
              f'healthy={(self.labels==0).sum()}, AD={(self.labels==1).sum()}')

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = np.array(self.X[idx], dtype=np.float32, copy=True)
        if self.mean is not None:
            x = (x - self.mean) / self.std
        return (torch.from_numpy(x.copy()),
                torch.tensor(int(self.labels[idx]), dtype=torch.long),
                torch.tensor(int(self.subjects[idx]), dtype=torch.long),
                torch.tensor(int(self.rates[idx]), dtype=torch.long))

# ## Step 4: Load train and validation folders
#
# Compute channel-wise normalization **only on training samples**. Check subject disjointness. No test data yet.

train_raw = EEGDataset(DATA_ROOT, 'Train')
# Compute statistics ONLY using train dataset (per EEG channel)
mean = np.asarray(train_raw.X).mean(axis=(0,1), dtype=np.float64).astype(np.float32)
std = np.asarray(train_raw.X).std(axis=(0,1), dtype=np.float64).astype(np.float32)
std = np.maximum(std, 1e-6)
np.savez(OUT_DIR / 'train_normalization.npz', mean=mean, std=std)
train_ds = EEGDataset(DATA_ROOT, 'Train', mean, std)
val_ds = EEGDataset(DATA_ROOT, 'Validation', mean, std)
train_ids, val_ids = set(train_ds.subjects.tolist()), set(val_ds.subjects.tolist())
assert train_ids.isdisjoint(val_ids), 'Subject leakage between train and validation!'
assert train_ds.shape[1:] == val_ds.shape[1:] == (100,19)
assert train_ds.meta['CHANNELS'] == val_ds.meta['CHANNELS']
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ---------- 3. Electrode coordinates and graph ----------

# ## Step 5: Define EEG electrode coordinates and graph
#
# Use metadata montage `standard_1020` and connect each electrode to its five closest neighbors.

def electrode_geometry(meta, k_neighbors=5):
    import mne
    montage = mne.channels.make_standard_montage(meta['MONTAGE'])
    positions = montage.get_positions()['ch_pos']
    positions_lower = {k.lower(): v for k,v in positions.items()}
    names = meta['CHANNELS']
    absent = [ch for ch in names if ch.lower() not in positions_lower]
    if absent:
        raise ValueError(f'Unknown montage channels: {absent}')
    coords = np.stack([positions_lower[ch.lower()] for ch in names]).astype(np.float32)
    coords -= coords.mean(axis=0,keepdims=True)
    coords /= max(float(np.linalg.norm(coords, axis=1).max()), 1e-6)
    d = np.linalg.norm(coords[:,None,:] - coords[None,:,:], axis=-1)
    C = len(names)
    adjacency = np.zeros((C,C), dtype=bool)
    for i in range(C):
        adjacency[i, np.argsort(d[i])[:k_neighbors+1]] = True
    adjacency |= adjacency.T
    np.fill_diagonal(adjacency, True)
    return torch.tensor(coords), torch.tensor(adjacency)

# ## Step 6: Create electrode geometry
#
# Inspect the 19×3 electrode positions and 19×19 graph.

coords, adjacency = electrode_geometry(train_ds.meta)

# ---------- 4. Proposed multi-view model ----------

# ## Step 7: Attention pooling
#
# Convert a sequence of tokens to one learned feature vector.

class AttentionPool(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.score = nn.Linear(d_model,1)
    def forward(self, tokens):
        weights = self.score(tokens).softmax(dim=1)
        return (tokens * weights).sum(dim=1)

# ## Step 8: 12-layer temporal LEAD-style Transformer
#
# Convert the 19 EEG channels into 38 patch tokens and model temporal relationships.

class TemporalLeadBranch(nn.Module):
    def __init__(self, channels, time_steps, coords):
        super().__init__()
        self.channels, self.patch_len, self.stride = channels, PATCH_LEN, STRIDE
        n_patches = 1 + (time_steps - PATCH_LEN) // STRIDE
        self.patch_projection = nn.Linear(PATCH_LEN,D_MODEL)
        self.temporal_position = nn.Parameter(torch.randn(1,1,n_patches,D_MODEL)*0.02)
        self.electrode_embedding = nn.Sequential(nn.Linear(3,64),nn.GELU(),nn.Linear(64,D_MODEL))
        self.sampling_embedding = nn.Embedding(2,D_MODEL)
        self.register_buffer('coords',coords)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,nhead=HEADS,dim_feedforward=D_FF,
            dropout=DROPOUT,activation='gelu',batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer,num_layers=LAYERS)
        self.pool = AttentionPool(D_MODEL)
    def forward(self,x,fs):
        B,T,C = x.shape
        patches = x.transpose(1,2).unfold(2,self.patch_len,self.stride) # [B,C,P,L]
        token = self.patch_projection(patches)                      # [B,C,P,D]
        token = token + self.temporal_position
        token = token + self.electrode_embedding(self.coords)[None,:,None,:]
        rate_idx = torch.where(fs==50,0,1).long()
        token = token + self.sampling_embedding(rate_idx)[:,None,None,:]
        token = token.reshape(B,-1,D_MODEL) # 19 channels x 2 patches = 38 tokens
        return self.pool(self.encoder(token))

# ## Step 9: Spectral branch
#
# Compute frequency-aware delta/theta/alpha/beta band features using the sample's recorded sampling rate.

class SpectralBranch(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.channels = channels
        self.mlp = nn.Sequential(
            nn.Linear(channels*4,128),nn.LayerNorm(128),nn.GELU(),
            nn.Dropout(DROPOUT),nn.Linear(128,D_MODEL)
        )
    def forward(self,x,fs):
        # Use per-sample actual fs: correct physical frequency bands at 50/100 Hz
        B,T,C = x.shape
        signal = x.transpose(1,2)
        signal = signal - signal.mean(dim=-1,keepdim=True)
        fft = torch.fft.rfft(signal,dim=-1)
        power = fft.abs().square() / (T*T)
        hz = torch.fft.rfftfreq(T,d=1.0).to(x.device)[None,:] * fs[:,None].float()
        feats = []
        for low,high in [(0.5,4),(4,8),(8,13),(13,25)]:
            mask = ((hz>=low)&(hz<high)).float()[:,None,:]
            band = (power*mask).sum(-1) / mask.sum(-1).clamp(min=1)
            feats.append(torch.log1p(band))
        features = torch.stack(feats,dim=-1).reshape(B,C*4)
        return self.mlp(features)

# ## Step 10: Spatial graph branch
#
# Learn electrode interactions using neighborhood-limited multihead attention.

class SpatialGraphBranch(nn.Module):
    def __init__(self,time_steps,coords,adjacency):
        super().__init__()
        self.channel_encoder = nn.Linear(time_steps,D_MODEL)
        self.coord_encoder = nn.Linear(3,D_MODEL)
        self.register_buffer('coords',coords)
        # MultiheadAttention boolean mask: True = BLOCK attention
        self.register_buffer('blocked_mask',~adjacency)
        self.attn = nn.MultiheadAttention(D_MODEL,HEADS,dropout=DROPOUT,batch_first=True)
        self.norm = nn.LayerNorm(D_MODEL)
        self.pool = AttentionPool(D_MODEL)
    def forward(self,x):
        h = self.channel_encoder(x.transpose(1,2)) + self.coord_encoder(self.coords)[None,:,:]
        out,_ = self.attn(h,h,h,attn_mask=self.blocked_mask,need_weights=False)
        return self.pool(self.norm(h+out))

# ## Step 11: Fuse branches and classify
#
# Combine temporal, spectral and spatial branches with a learned softmax gate and classify Healthy vs AD.

class NeuroFusionLEAD(nn.Module):
    def __init__(self,coords,adjacency):
        super().__init__()
        C = coords.size(0)
        self.temporal = TemporalLeadBranch(C,100,coords)
        self.spectral = SpectralBranch(C)
        self.spatial = SpatialGraphBranch(100,coords,adjacency)
        self.gate = nn.Sequential(nn.Linear(3*D_MODEL,128),nn.GELU(),nn.Linear(128,3))
        self.head = nn.Sequential(nn.LayerNorm(D_MODEL),nn.Dropout(DROPOUT),nn.Linear(D_MODEL,2))
    def forward(self,x,fs):
        t = self.temporal(x,fs)
        s = self.spectral(x,fs)
        g = self.spatial(x)
        weights = self.gate(torch.cat((t,s,g),dim=-1)).softmax(dim=-1)
        fused = (torch.stack((t,s,g),dim=1)*weights.unsqueeze(-1)).sum(dim=1)
        return self.head(fused)

# Consistency is weak regularization applied to probabilities from same subject in batch
# The labels are constant per subject in this dataset.

# ## Step 12: Subject-consistency regularizer
#
# Encourage segment predictions from the same subject to agree during training.

def consistency_loss(logits,subjects):
    probs = logits.softmax(dim=1)
    terms = []
    for sid in torch.unique(subjects):
        p = probs[subjects==sid]
        if len(p)>1:
            terms.append(((p-p.mean(dim=0,keepdim=True))**2).mean())
    return torch.stack(terms).mean() if terms else logits.sum()*0.0

# ## Step 13: Initialize and verify model
#
# Run one small input batch to confirm the model outputs two logits per segment.

model = NeuroFusionLEAD(coords,adjacency).to(DEVICE)
print('Trainable parameters:',sum(p.numel() for p in model.parameters() if p.requires_grad))
# Sanity check, no test data used
sample_x,_,_,sample_fs=next(iter(train_loader))
with torch.no_grad():
    print('Output shape:',model(sample_x[:2].to(DEVICE),sample_fs[:2].to(DEVICE)).shape)

# ---------- 5. Train / Validate (never look at Test here) ----------

# ## Step 14: Optimizer and scheduler
#
# Use AdamW and learning-rate reduction based on validation loss.

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=0.5,patience=5)
best_loss = float('inf')
no_improve = 0
history = []
checkpoint = OUT_DIR / 'best_neurofusion_lead.pt'

# ## Step 15: Reusable training/validation pass
#
# One function used for both training and validation; gradients only in training.

def run_epoch(loader,training=False):
    model.train(training)
    total_loss, all_y, all_pred = 0.0, [], []
    for x,y,subjects,fs in loader:
        x,y,subjects,fs = (a.to(DEVICE) for a in (x,y,subjects,fs))
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(x,fs)
            ce = criterion(logits,y)
            loss = ce + SUBJECT_LOSS_WEIGHT*consistency_loss(logits,subjects) if training else ce
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.0)
                optimizer.step()
        total_loss += ce.detach().item()*x.size(0)  # report CE comparable on train/val
        all_y.extend(y.detach().cpu().numpy())
        all_pred.extend(logits.argmax(dim=1).detach().cpu().numpy())
    return total_loss/len(loader.dataset), accuracy_score(all_y,all_pred)

# ## Step 16: Training and validation loop
#
# Train until 100 epochs maximum, with validation-based early stopping and best checkpoint saving.

for epoch in range(1,EPOCHS+1):
    train_loss,train_acc = run_epoch(train_loader,training=True)
    val_loss,val_acc = run_epoch(val_loader,training=False)
    scheduler.step(val_loss)
    history.append(dict(epoch=epoch,train_loss=train_loss,train_acc=train_acc,
                        val_loss=val_loss,val_acc=val_acc))
    print(f'Epoch {epoch:03d} | train {train_loss:.4f}/{train_acc:.3f} '
          f'| val {val_loss:.4f}/{val_acc:.3f}')
    if val_loss < best_loss-1e-5:
        best_loss,no_improve = val_loss,0
        torch.save({'model':model.state_dict(),'mean':mean,'std':std,
                    'epoch':epoch,'val_loss':val_loss,'config':{'layers':LAYERS,'d_model':D_MODEL}},checkpoint)
        print('  Saved best validation checkpoint')
    else:
        no_improve+=1
        if no_improve>=PATIENCE:
            print('Early stopping')
            break

# ## Step 17: Plot learning curves
#
# Plot the learning curves after training and save the CSV.

pd.DataFrame(history).to_csv(OUT_DIR/'training_history.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(12,4))
axes[0].plot([r['train_loss'] for r in history],label='Train')
axes[0].plot([r['val_loss'] for r in history],label='Validation')
axes[0].set_title('Cross-entropy loss');axes[0].legend()
axes[1].plot([r['train_acc'] for r in history],label='Train')
axes[1].plot([r['val_acc'] for r in history],label='Validation')
axes[1].set_title('Accuracy');axes[1].legend()
fig.tight_layout();fig.savefig(OUT_DIR/'learning_curves.png',dpi=160);plt.show()

# ---------- 6. TEST ONLY AFTER model selection ----------
# For a strict one-time held-out evaluation, do not repeatedly tune from this result.

# ## Step 18: Validation prediction diagnostics
#
# Before touching Test, examine predictions from the best checkpoint.

# Validation-only diagnostics: best checkpoint (NO Test data here)
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, precision_recall_curve
saved_val = torch.load(checkpoint, map_location=DEVICE, weights_only=False)
model.load_state_dict(saved_val['model'])
model.eval()
val_true, val_prob, val_subjects, val_rates = [], [], [], []
with torch.no_grad():
    for x, y, subject, fs in val_loader:
        logits = model(x.to(DEVICE), fs.to(DEVICE))
        val_prob.extend(logits.softmax(dim=1)[:,1].cpu().tolist())
        val_true.extend(y.tolist())
        val_subjects.extend(subject.tolist())
        val_rates.extend(fs.tolist())
val_true, val_prob = np.asarray(val_true, dtype=int), np.asarray(val_prob)
val_subjects, val_rates = np.asarray(val_subjects), np.asarray(val_rates)
val_pred = (val_prob >= 0.5).astype(int)
print('Best validation epoch:', saved_val['epoch'])
print('Validation accuracy:', accuracy_score(val_true,val_pred))
print('Validation confusion matrix:\n',confusion_matrix(val_true,val_pred,labels=[0,1]))


# ## Step 19: Validation confusion, ROC, and PR curves
#
# Check classification errors and discrimination on validation only.

fig, axes = plt.subplots(1,3,figsize=(15,4))
ConfusionMatrixDisplay.from_predictions(val_true,val_pred,labels=[0,1],
    display_labels=['Healthy','AD'],ax=axes[0],colorbar=False)
axes[0].set_title('Validation confusion matrix')
if len(np.unique(val_true))==2:
    from sklearn.metrics import roc_curve, precision_recall_curve
    fpr,tpr,_=roc_curve(val_true,val_prob)
    prec,rec,_=precision_recall_curve(val_true,val_prob)
    axes[1].plot(fpr,tpr,label=f'AUROC={roc_auc_score(val_true,val_prob):.3f}')
    axes[1].plot([0,1],[0,1],'--');axes[1].legend()
    axes[2].plot(rec,prec,label=f'AP={average_precision_score(val_true,val_prob):.3f}')
    axes[2].legend()
axes[1].set_title('Validation ROC');axes[1].set_xlabel('FPR');axes[1].set_ylabel('TPR')
axes[2].set_title('Validation precision–recall');axes[2].set_xlabel('Recall');axes[2].set_ylabel('Precision')
fig.tight_layout();fig.savefig(OUT_DIR/'validation_diagnostics.png',dpi=200);plt.show()


# ## Step 20: Subject-level validation and sampling rates
#
# Validate independently over subjects and within 50/100 Hz subsets.

# Pool segments to subject-level AD probability; inspect subject generalization.
val_subject_rows=[]
for sid in np.unique(val_subjects):
    mask=val_subjects==sid
    labels=np.unique(val_true[mask])
    assert len(labels)==1, f'Subject {sid} has conflicting labels'
    val_subject_rows.append({'subject':int(sid),'true':int(labels[0]),
                             'prob_ad':float(val_prob[mask].mean()),'n':int(mask.sum())})
val_subject_df=pd.DataFrame(val_subject_rows)
val_subject_df['pred']=(val_subject_df['prob_ad']>=0.5).astype(int)
print(val_subject_df.to_string(index=False))
print('Validation subject accuracy:',accuracy_score(val_subject_df.true,val_subject_df.pred))
for rate in [50,100]:
    mask=val_rates==rate
    print(f'Validation at {rate} Hz:',accuracy_score(val_true[mask],val_pred[mask]))
val_subject_df.to_csv(OUT_DIR/'validation_subject_predictions.csv',index=False)


# ## Step 21: Load untouched test set
#
# Only now load Test, after the best checkpoint has been chosen.

test_ds = EEGDataset(DATA_ROOT,'Test',mean,std)
assert train_ids.isdisjoint(set(test_ds.subjects.tolist()))
assert val_ids.isdisjoint(set(test_ds.subjects.tolist()))
test_loader = DataLoader(test_ds,batch_size=BATCH_SIZE,shuffle=False,num_workers=0)
saved = torch.load(checkpoint,map_location=DEVICE,weights_only=False)
model.load_state_dict(saved['model'])
model.eval()

# ## Step 22: Run test inference
#
# Generate segment-level predictions with the best checkpoint.

true,probs,subject_ids,frequencies=[],[],[],[]
with torch.no_grad():
    for x,y,subjects,fs in test_loader:
        logits = model(x.to(DEVICE),fs.to(DEVICE))
        probs.extend(logits.softmax(dim=-1)[:,1].cpu().numpy().tolist())
        true.extend(y.numpy().tolist())
        subject_ids.extend(subjects.numpy().tolist())
        frequencies.extend(fs.numpy().tolist())
true=np.asarray(true,dtype=int)
probs=np.asarray(probs)
pred=(probs>=0.5).astype(int)
subject_ids=np.asarray(subject_ids)
frequencies=np.asarray(frequencies)

# ## Step 23: Evaluation metrics
#
# Create helper reporting accuracy, precision, recall, F1, confusion matrix, AUROC and AUPRC.

def show_metrics(y,p,label):
    pred=(np.asarray(p)>=0.5).astype(int)
    y=np.asarray(y,dtype=int)
    print(f'\n{label} (n={len(y)})')
    print('Accuracy:',accuracy_score(y,pred))
    print('Precision:',precision_score(y,pred,zero_division=0))
    print('Recall:',recall_score(y,pred,zero_division=0))
    print('F1:',f1_score(y,pred,zero_division=0))
    print('Confusion matrix [Healthy, AD]:\n',confusion_matrix(y,pred,labels=[0,1]))
    if len(np.unique(y))==2:
        print('AUROC:',roc_auc_score(y,p))
        print('AUPRC:',average_precision_score(y,p))

# ## Step 24: Test segment and rate performance
#
# Report overall segment metrics and 50/100 Hz results.

show_metrics(true,probs,'TEST: EEG segments')
for rate in [50,100]:
    mask=(frequencies==rate)
    show_metrics(true[mask],probs[mask],f'TEST: {rate} Hz')

# ## Step 25: Test subject-level evaluation
#
# Average probabilities by subject and report subject-level classification.

subject_rows=[]
for sid in np.unique(subject_ids):
    ix=subject_ids==sid
    labels_here=np.unique(true[ix])
    if len(labels_here)!=1:
        raise ValueError(f'Subject {sid} has inconsistent diagnosis labels')
    # Mean predicted AD probability per subject, threshold 0.5
    subject_rows.append({'subject':int(sid),'true':int(labels_here[0]),
                         'prob_ad':float(probs[ix].mean()),'segments':int(ix.sum())})
subject_df=pd.DataFrame(subject_rows)
show_metrics(subject_df['true'].to_numpy(),subject_df['prob_ad'].to_numpy(),'TEST: subjects')
pd.DataFrame({'true':true,'prob_ad':probs,'pred':pred,'subject':subject_ids,
              'sampling_rate':frequencies}).to_csv(OUT_DIR/'test_segment_predictions.csv',index=False)
subject_df.to_csv(OUT_DIR/'test_subject_predictions.csv',index=False)
print('\nSaved outputs in:', OUT_DIR)

# ## Step 26: OPTIONAL — Integrated Gradients XAI
#
# Only after the evaluation, compute input attributions for one selected example. This is computationally expensive with 12 Transformer layers.

# Optional post-training explanation: Integrated Gradients on a TEST segment.
# Run only after the final evaluation; do not tune the model from test explanations.
XAI_DIR = OUT_DIR/'xai'
XAI_DIR.mkdir(parents=True,exist_ok=True)

def integrated_gradients(x, fs, target_class=1, steps=32):
    model.eval()
    x=x.to(DEVICE).float().unsqueeze(0)
    fs=fs.to(DEVICE).long().unsqueeze(0)
    baseline=torch.zeros_like(x) # corresponds to train-channel mean after normalization
    accumulated=torch.zeros_like(x)
    for k in range(steps):
        a=(k+0.5)/steps
        xi=(baseline + a*(x-baseline)).detach().requires_grad_(True)
        output=model(xi,fs)
        grad=torch.autograd.grad(output[:,target_class].sum(),xi)[0]
        accumulated+=grad.detach()
    return ((x-baseline)*accumulated/steps)[0].detach().cpu().numpy()

# Use first example only for an illustrative explanation (not evidence of biomarkers).
x0,y0,sid0,fs0=test_ds[0]
ig_values=integrated_gradients(x0,fs0,target_class=1,steps=32)
print('Attributions (time,channels):',ig_values.shape,'Subject:',int(sid0))


# ## Step 27: OPTIONAL — XAI time–channel heatmap
#
# Plot which time points/channels influence the AD logit *for one sample*. This is not clinical localization.

# XAI: time × electrode importance for one segment
names=test_ds.meta['CHANNELS']
fig,ax=plt.subplots(figsize=(11,5))
img=ax.imshow(np.abs(ig_values).T,origin='lower',aspect='auto',cmap='magma')
ax.set_yticks(np.arange(len(names)));ax.set_yticklabels(names)
ax.set_xlabel('Time step (100 samples)');ax.set_ylabel('EEG channel')
ax.set_title('Absolute Integrated Gradients toward AD logit')
fig.colorbar(img,ax=ax,label='Attribution magnitude')
fig.tight_layout();fig.savefig(XAI_DIR/'integrated_gradients_heatmap.png',dpi=200);plt.show()
channel_attr=np.abs(ig_values).mean(axis=0)
fig,ax=plt.subplots(figsize=(11,3))
ax.bar(names,channel_attr);ax.tick_params(axis='x',rotation=60)
ax.set_ylabel('Mean absolute attribution')
fig.tight_layout();fig.savefig(XAI_DIR/'ig_channel_importance.png',dpi=200);plt.show()


# ## Step 28: OPTIONAL — Gated fusion explanation
#
# Inspect how the network combines temporal, spectral, and spatial features. Interpret cautiously.

# XAI: learned fusion gate. Weights describe representation mixing,
# not causal percentage contributions.
with torch.no_grad():
    xi=x0.unsqueeze(0).to(DEVICE)
    fi=fs0.view(1).to(DEVICE)
    t=model.temporal(xi,fi)
    s=model.spectral(xi,fi)
    g=model.spatial(xi)
    gate_w=model.gate(torch.cat([t,s,g],dim=-1)).softmax(-1)[0].cpu().numpy()
fig,ax=plt.subplots(figsize=(5,3))
ax.bar(['Temporal','Spectral','Spatial'],gate_w)
ax.set_ylim(0,1);ax.set_ylabel('Gate weight')
ax.set_title(f'Fusion weights: subject {int(sid0)}')
fig.tight_layout();fig.savefig(XAI_DIR/'fusion_weights.png',dpi=200);plt.show()
print(dict(zip(['Temporal','Spectral','Spatial'],np.round(gate_w,3))))


# ## Research checks before making strong claims
#
# - Repeat training over multiple seeds and independent **subject-level** partitions (ideally external data) before publication-level generalization claims.
# - Inspect source/acquisition artifacts and near-duplicates in addition to exact duplicate checks.
# - Compare with the prior 3-layer Transformer and ablate each proposed branch on identical partitions.
# - Integrated Gradients is baseline-dependent; gate weights alone are **not causal explanations**. Validate explanations for stability across subjects.
# - Never modify model choices after inspecting the held-out Test results; reserve a new holdout for follow-up model development.
