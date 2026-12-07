import argparse
import csv
import os
import random
import time

import numpy as np
import torch

import util
from engine import trainer

parser = argparse.ArgumentParser()
parser.add_argument('--device',type=str,default='cuda:0',help='')
parser.add_argument('--data',type=str,default='data/METR-LA-ref',help='data path (a regime folder from prepare_regimes.py)')
parser.add_argument('--adjdata',type=str,default='data/sensor_graph/adj_mx.pkl',help='adj data path')
parser.add_argument('--adjtype',type=str,default='doubletransition',help='adj type (doubletransition, doubleidentity, ...)')
parser.add_argument('--gcn_bool',action='store_true',help='whether to add graph convolution layer')
parser.add_argument('--aptonly',action='store_true',help='whether only adaptive adj')
parser.add_argument('--addaptadj',action='store_true',help='whether add adaptive adj')
parser.add_argument('--randomadj',action='store_true',help='whether random initialize adaptive adj')
parser.add_argument('--dual_adaptive',action='store_true',help='use A and A^T/rowsum(A^T) for the adaptive graph (Eq. 7)')
parser.add_argument('--adptype',type=str,default='linear',choices=['linear','nonlinear'],help='adaptive graph formula: linear (A_lin) or nonlinear (A_nl, STIGNF)')
parser.add_argument('--dynamicadj',action='store_true',help='main graph layers use only the input-conditioned graph A_dyn; --adjtype sets the hypernetwork prior (doubletransition = A_dist, doubleidentity = I_N)')
parser.add_argument('--model',type=str,default='gwnet',choices=['gwnet','stignf'],help='Graph WaveNet backbone or the full STIGNF model')
parser.add_argument('--optimizer',type=str,default='adam',choices=['adam','adamw'],help='STIGNF paper uses adamw')
parser.add_argument('--se_path',type=str,default=None,help='STIGNF: node2vec spatial embedding file')
parser.add_argument('--d_model',type=int,default=64,help='STIGNF hidden size D')
parser.add_argument('--num_heads',type=int,default=8,help='STIGNF transform-attention heads')
parser.add_argument('--enc_layers',type=int,default=1,help='STIGNF encoder blocks')
parser.add_argument('--dec_layers',type=int,default=1,help='STIGNF decoder blocks')
parser.add_argument('--tcnn_kernels',type=int,nargs=2,default=[3,2],help='STIGNF TCNN kernel sizes k1 k2')
parser.add_argument('--steps_per_day',type=int,default=288,help='time steps per day (288 for 5-minute data)')
parser.add_argument('--no_dow',action='store_true',help='STIGNF: leave day-of-week out of the spatial-temporal embedding')
parser.add_argument('--seq_length',type=int,default=12,help='')
parser.add_argument('--nhid',type=int,default=32,help='')
parser.add_argument('--in_dim',type=int,default=2,help='inputs dimension')
parser.add_argument('--num_nodes',type=int,default=207,help='number of nodes')
parser.add_argument('--batch_size',type=int,default=64,help='batch size')
parser.add_argument('--learning_rate',type=float,default=0.001,help='learning rate')
parser.add_argument('--dropout',type=float,default=0.3,help='dropout rate')
parser.add_argument('--weight_decay',type=float,default=0.0001,help='weight decay rate')
parser.add_argument('--epochs',type=int,default=100,help='maximum number of epochs')
parser.add_argument('--milestones',type=str,default='30,70,90',help="epochs at which the learning rate decays ('none' = constant rate)")
parser.add_argument('--lr_gamma',type=float,default=0.1,help='learning-rate decay factor')
parser.add_argument('--patience',type=int,default=15,help='early-stopping patience on validation MAE')
parser.add_argument('--print_every',type=int,default=50,help='')
parser.add_argument('--seed',type=int,default=42,help='random seed')
parser.add_argument('--run_name',type=str,default='run',help='name written into the timing file')
parser.add_argument('--run_dir',type=str,default='./garage/run',help='folder for checkpoint, metrics and per-window errors')
parser.add_argument('--timing_csv',type=str,default='',help='file that receives the computational-cost row')

args = parser.parse_args()

# Extra test subsets written by prepare_regimes.py (used when present)
TEST_SUBSETS = ['test', 'test_wkday', 'test_wkend']


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def load_subset(data_dir, name, scaler, batch_size):
    """Load a test subset with the training regime's scaler (same as util.load_dataset)."""
    path = os.path.join(data_dir, name + '.npz')
    if not os.path.exists(path):
        return None
    d = np.load(path)
    x, y = d['x'].copy(), d['y']
    x[..., 0] = scaler.transform(x[..., 0])
    return {'loader': util.DataLoader(x, y, batch_size), 'y': y}


def to_inputs(x, y, device):
    """numpy batch (B, T, N, C) -> (model input, target speed, ycov).
    Graph WaveNet gets the first in_dim channels (all of them for 2-channel data).
    STIGNF gets every input channel plus ycov = the future steps' calendar
    channels (time of day [, day of week]); never the future speeds."""
    x = torch.Tensor(x).to(device).transpose(1, 3)   # (B, C, N, T)
    y = torch.Tensor(y).to(device).transpose(1, 3)
    if args.model == 'stignf':
        return x, y[:, 0, :, :], y[:, 1:, :, :]
    return x[:, :args.in_dim], y[:, 0, :, :], None


def predict(engine, loader, device):
    outputs = []
    engine.model.eval()
    with torch.no_grad():
        for x, y in loader.get_iterator():
            testx, _, ycov = to_inputs(x, y, device)
            if args.model == 'stignf':
                preds = engine.model(testx, ycov).transpose(1, 3)   # (B, 1, N, 12)
            else:
                preds = engine.model(testx).transpose(1, 3)          # (B, 1, N, 12)
            outputs.append(preds[:, 0, :, :])
    return torch.cat(outputs, dim=0)


def evaluate(engine, subset, scaler, device):
    """Per-horizon metrics + per-window masked MAE (averaged over sensors and horizons)."""
    realy = torch.Tensor(subset['y']).to(device).transpose(1, 3)[:, 0, :, :]   # (S, N, 12)
    yhat = predict(engine, subset['loader'], device)[:realy.size(0), ...]
    pred = scaler.inverse_transform(yhat)
    rows = []
    for h in range(args.seq_length):
        mae, mape, rmse = util.metric(pred[:, :, h], realy[:, :, h])
        rows.append((h + 1, mae, mape, rmse))
    mask = (realy != 0).float()
    abs_err = torch.abs(pred - realy) * mask
    denom = mask.sum(dim=(1, 2))
    window_mae = torch.where(denom > 0, abs_err.sum(dim=(1, 2)) / denom.clamp(min=1),
                             torch.full_like(denom, float('nan')))
    return rows, window_mae.cpu().numpy()


def main():
    set_seed(args.seed)
    os.makedirs(args.run_dir, exist_ok=True)
    ckpt_path = os.path.join(args.run_dir, 'best.pth')

    # load data
    device = torch.device(args.device)
    sensor_ids, sensor_id_to_ind, adj_mx = util.load_adj(args.adjdata, args.adjtype)
    dataloader = util.load_dataset(args.data, args.batch_size, args.batch_size, args.batch_size)
    scaler = dataloader['scaler']
    supports = [torch.tensor(i).to(device) for i in adj_mx]

    print(args, flush=True)

    if args.randomadj:
        adjinit = None
    else:
        adjinit = supports[0]

    if args.aptonly:
        supports = None

    stignf_kwargs = None
    if args.model == 'stignf':
        if args.se_path is None:
            raise ValueError('--model stignf needs --se_path (make one with generate_se.py)')
        stignf_kwargs = dict(se=util.load_se(args.se_path, args.num_nodes), in_len=args.seq_length,
                             d_model=args.d_model, num_heads=args.num_heads, adp_dim=None,
                             enc_layers=args.enc_layers, dec_layers=args.dec_layers,
                             kernel_sizes=tuple(args.tcnn_kernels), steps_per_day=args.steps_per_day,
                             use_dow=not args.no_dow, in_dim=1)

    engine = trainer(scaler, args.in_dim, args.seq_length, args.num_nodes, args.nhid, args.dropout,
                     args.learning_rate, args.weight_decay, device, supports, args.gcn_bool, args.addaptadj,
                     adjinit, dual_adaptive=args.dual_adaptive, adptype=args.adptype,
                     dynamicadj=args.dynamicadj, model_type=args.model, stignf_kwargs=stignf_kwargs,
                     optimizer=args.optimizer)

    n_params = sum(p.numel() for p in engine.model.parameters() if p.requires_grad)
    print("Trainable parameters: {:,}".format(n_params), flush=True)

    milestones = [] if args.milestones.strip().lower() == 'none' else \
        [int(m) for m in args.milestones.split(',') if m.strip()]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(engine.optimizer, milestones=milestones, gamma=args.lr_gamma)

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    print("start training...", flush=True)
    history = []
    train_time = []
    best_val, best_epoch, wait = float('inf'), 0, 0
    for i in range(1, args.epochs + 1):
        train_loss, train_mape, train_rmse = [], [], []
        sync(device)
        t1 = time.time()
        dataloader['train_loader'].shuffle()
        for iter, (x, y) in enumerate(dataloader['train_loader'].get_iterator()):
            trainx, trainy, trainycov = to_inputs(x, y, device)
            metrics = engine.train(trainx, trainy, trainycov)
            train_loss.append(metrics[0])
            train_mape.append(metrics[1])
            train_rmse.append(metrics[2])
            if iter % args.print_every == 0:
                log = 'Iter: {:03d}, Train Loss: {:.4f}, Train MAPE: {:.4f}, Train RMSE: {:.4f}'
                print(log.format(iter, train_loss[-1], train_mape[-1], train_rmse[-1]), flush=True)
        sync(device)
        t2 = time.time()
        train_time.append(t2 - t1)

        # validation
        valid_loss, valid_mape, valid_rmse = [], [], []
        s1 = time.time()
        for iter, (x, y) in enumerate(dataloader['val_loader'].get_iterator()):
            testx, testy, testycov = to_inputs(x, y, device)
            metrics = engine.eval(testx, testy, testycov)
            valid_loss.append(metrics[0])
            valid_mape.append(metrics[1])
            valid_rmse.append(metrics[2])
        sync(device)
        s2 = time.time()

        lr = engine.optimizer.param_groups[0]['lr']
        mtrain_loss, mtrain_mape, mtrain_rmse = np.mean(train_loss), np.mean(train_mape), np.mean(train_rmse)
        mvalid_loss, mvalid_mape, mvalid_rmse = np.mean(valid_loss), np.mean(valid_mape), np.mean(valid_rmse)
        history.append((i, mtrain_loss, mvalid_loss, mvalid_mape, mvalid_rmse, lr, t2 - t1, s2 - s1))

        log = ('Epoch: {:03d}, Train Loss: {:.4f}, Train MAPE: {:.4f}, Train RMSE: {:.4f}, Valid Loss: {:.4f}, '
               'Valid MAPE: {:.4f}, Valid RMSE: {:.4f}, LR: {:.6f}, Training Time: {:.4f}/epoch')
        print(log.format(i, mtrain_loss, mtrain_mape, mtrain_rmse, mvalid_loss, mvalid_mape, mvalid_rmse,
                         lr, (t2 - t1)), flush=True)

        # keep only the best checkpoint; early stopping on validation MAE
        if mvalid_loss < best_val:
            best_val, best_epoch, wait = mvalid_loss, i, 0
            torch.save(engine.model.state_dict(), ckpt_path)
        else:
            wait += 1
            if wait >= args.patience:
                print("Early stopping at epoch {} (best epoch {}, valid MAE {:.4f})".format(i, best_epoch, best_val),
                      flush=True)
                break
        scheduler.step()

    epochs_run = len(train_time)
    print("Average Training Time: {:.4f} secs/epoch".format(np.mean(train_time)))

    with open(os.path.join(args.run_dir, 'history.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['epoch', 'train_mae', 'val_mae', 'val_mape', 'val_rmse', 'lr', 'train_s', 'val_s'])
        w.writerows(history)

    # testing with the best model
    engine.model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    print("Training finished")
    print("Best epoch:", best_epoch, "| valid MAE on best model:", round(best_val, 4))

    results = []
    test_pred_s = float('nan')
    for name in TEST_SUBSETS:
        if name == 'test':
            subset = {'loader': dataloader['test_loader'], 'y': dataloader['y_test']}
            sync(device)
            p1 = time.time()
            predict(engine, subset['loader'], device)
            sync(device)
            test_pred_s = time.time() - p1          # time to predict the full test set
        else:
            subset = load_subset(args.data, name, scaler, args.batch_size)
            if subset is None:
                continue
        rows, window_mae = evaluate(engine, subset, scaler, device)
        np.save(os.path.join(args.run_dir, 'window_mae_{}.npy'.format(name)), window_mae)
        for h, mae, mape, rmse in rows:
            print('[{}] horizon {:d}: Test MAE {:.4f}, MAPE {:.4f}, RMSE {:.4f}'.format(name, h, mae, mape, rmse))
            results.append((name, h, mae, mape, rmse))
        avg = np.mean([r[1:] for r in rows], axis=0)
        print('[{}] average over {} horizons: Test MAE {:.4f}, MAPE {:.4f}, RMSE {:.4f}'.format(
            name, args.seq_length, *avg), flush=True)
        results.append((name, 'avg', *avg))

    with open(os.path.join(args.run_dir, 'metrics.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['subset', 'horizon', 'mae', 'mape', 'rmse'])
        w.writerows(results)

    peak_mb = (torch.cuda.max_memory_allocated(device) / 2**20) if device.type == 'cuda' else float('nan')
    cost = {
        'run': args.run_name,
        'params': n_params,
        'peak_gpu_mem_mb': round(peak_mb, 1),
        'mean_epoch_s': round(float(np.mean(train_time)), 3),
        'test_pred_s': round(test_pred_s, 3),
        'epochs_run': epochs_run,
        'best_epoch': best_epoch,
        'best_val_mae': round(float(best_val), 4),
        'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        'torch': torch.__version__,
    }
    print("Cost:", cost, flush=True)
    if args.timing_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.timing_csv)), exist_ok=True)
        new = not os.path.exists(args.timing_csv)
        with open(args.timing_csv, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(cost))
            if new:
                w.writeheader()
            w.writerow(cost)


if __name__ == "__main__":
    t1 = time.time()
    main()
    t2 = time.time()
    print("Total time spent: {:.4f}".format(t2 - t1))
