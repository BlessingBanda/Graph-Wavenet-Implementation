import torch
import numpy as np
import argparse
import time
import util
import matplotlib.pyplot as plt
from engine import trainer

parser = argparse.ArgumentParser()
parser.add_argument('--device',type=str,default='cuda:3',help='')
parser.add_argument('--data',type=str,default='data/METR-LA',help='data path')
parser.add_argument('--adjdata',type=str,default='data/sensor_graph/adj_mx.pkl',help='adj data path')
parser.add_argument('--adjtype',type=str,default='doubletransition',help='adj type')
parser.add_argument('--gcn_bool',action='store_true',help='whether to add graph convolution layer')
parser.add_argument('--aptonly',action='store_true',help='whether only adaptive adj')
parser.add_argument('--addaptadj',action='store_true',help='whether add adaptive adj')
parser.add_argument('--randomadj',action='store_true',help='whether random initialize adaptive adj')
parser.add_argument('--seq_length',type=int,default=12,help='')
parser.add_argument('--nhid',type=int,default=32,help='')
parser.add_argument('--in_dim',type=int,default=2,help='inputs dimension')
parser.add_argument('--num_nodes',type=int,default=207,help='number of nodes')
parser.add_argument('--batch_size',type=int,default=64,help='batch size')
parser.add_argument('--learning_rate',type=float,default=0.001,help='learning rate')
parser.add_argument('--dropout',type=float,default=0.3,help='dropout rate')
parser.add_argument('--weight_decay',type=float,default=0.0001,help='weight decay rate')
parser.add_argument('--epochs',type=int,default=100,help='')
parser.add_argument('--print_every',type=int,default=50,help='')
parser.add_argument('--seed',type=int,default=99,help='random seed')
parser.add_argument('--save',type=str,default='./garage/metr',help='save path')
parser.add_argument('--expid',type=int,default=1,help='experiment id')

#Adding command for hypernet
parser.add_argument('--dynamicadj', action='store_true', help='use input-conditioned dynamic adjacency')

# --- STIGNF: new options (all defaults reproduce the previous behaviour) ---
parser.add_argument('--model', type=str, default='gwnet', choices=['gwnet', 'stignf'],
                    help='gwnet = Graph WaveNet backbone (the graph is chosen by the flags above); stignf = full STIGNF model')
parser.add_argument('--adptype', type=str, default='linear', choices=['linear', 'nonlinear'],
                    help='adaptive graph formula: linear = Graph WaveNet, nonlinear = STIGNF Eq. 6')
parser.add_argument('--adp_dim', type=int, default=None,
                    help='node-embedding size of the adaptive graph (default: 10 for gwnet, d_model for stignf)')
parser.add_argument('--se_path', type=str, default=None, help='node2vec spatial embedding file (stignf only)')
parser.add_argument('--d_model', type=int, default=64, help='STIGNF hidden size D')
parser.add_argument('--num_heads', type=int, default=8, help='STIGNF transform-attention heads')
parser.add_argument('--enc_layers', type=int, default=1, help='STIGCN blocks in the STIGNF encoder')
parser.add_argument('--dec_layers', type=int, default=1, help='STIGCN blocks in the STIGNF decoder')
parser.add_argument('--tcnn_kernels', type=int, nargs=2, default=[3, 2], help='STIGNF TCNN kernel sizes k1 k2')
parser.add_argument('--steps_per_day', type=int, default=288, help='time steps per day (288 for 5-minute data)')
parser.add_argument('--no_dow', action='store_true', help='STIGNF: leave day-of-week out of the spatial-temporal embedding')
parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'adamw'], help='STIGNF paper uses adamw')
parser.add_argument('--lr_milestones', type=int, nargs='*', default=[],
                    help='epochs at which the learning rate is multiplied by --lr_gamma (e.g. 30 70 90); empty = constant')
parser.add_argument('--lr_gamma', type=float, default=0.1, help='learning-rate decay factor')
parser.add_argument('--patience', type=int, default=0,
                    help='early stopping: stop after this many epochs without a lower validation loss (0 = off)')

args = parser.parse_args()




def main():
    #set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    #load data
    device = torch.device(args.device)
    sensor_ids, sensor_id_to_ind, adj_mx = util.load_adj(args.adjdata,args.adjtype)
    dataloader = util.load_dataset(args.data, args.batch_size, args.batch_size, args.batch_size)
    scaler = dataloader['scaler']
    supports = [torch.tensor(i).to(device) for i in adj_mx]

    print(args)

    if args.randomadj:
        adjinit = None
    else:
        adjinit = supports[0]

    if args.aptonly:
        supports = None

    # --- STIGNF: settings for the full STIGNF model (ignored when --model gwnet)
    stignf_kwargs = None
    if args.model == 'stignf':
        if args.se_path is None:
            raise ValueError('--model stignf needs --se_path (make one with generate_se.py)')
        stignf_kwargs = dict(se=util.load_se(args.se_path, args.num_nodes), in_len=args.seq_length,
                             d_model=args.d_model, num_heads=args.num_heads, adp_dim=args.adp_dim,
                             enc_layers=args.enc_layers, dec_layers=args.dec_layers,
                             kernel_sizes=tuple(args.tcnn_kernels), steps_per_day=args.steps_per_day,
                             use_dow=not args.no_dow, in_dim=1)
    adp_dim = args.adp_dim if args.adp_dim is not None else 10

    engine = trainer(scaler, args.in_dim, args.seq_length, args.num_nodes, args.nhid, args.dropout,
                     args.learning_rate, args.weight_decay, device, supports, args.gcn_bool, args.addaptadj,
                     adjinit, args.dynamicadj, adptype=args.adptype, adp_dim=adp_dim,
                     model_type=args.model, stignf_kwargs=stignf_kwargs, optimizer=args.optimizer)
    print('number of trainable parameters:', sum(p.numel() for p in engine.model.parameters() if p.requires_grad))

    # --- STIGNF: optional learning-rate schedule (constant learning rate when no milestones are given)
    scheduler = None
    if args.lr_milestones:
        scheduler = torch.optim.lr_scheduler.MultiStepLR(engine.optimizer, milestones=args.lr_milestones,
                                                         gamma=args.lr_gamma)

    # --- STIGNF: turn one numpy batch into the tensors each model expects.
    # Batches are (B, T, N, C) with channels [speed, time of day] or [speed, time of day, day of week].
    # Graph WaveNet gets the first in_dim channels; STIGNF gets all of them plus the
    # future steps' calendar channels (ycov). The target is always y's speed channel.
    def to_model_inputs(x, y):
        x = torch.Tensor(x).to(device).transpose(1, 3)   # (B, C, N, T)
        y = torch.Tensor(y).to(device).transpose(1, 3)
        if args.model == 'stignf':
            return x, y[:, 0, :, :], y[:, 1:, :, :]
        return x[:, :args.in_dim], y[:, 0, :, :], None


    print("start training...",flush=True)
    his_loss =[]
    val_time = []
    train_time = []
    best_valid, epochs_since_best = float('inf'), 0
    for i in range(1,args.epochs+1):
        #if i % 10 == 0:
            #lr = max(0.000002,args.learning_rate * (0.1 ** (i // 10)))
            #for g in engine.optimizer.param_groups:
                #g['lr'] = lr
        train_loss = []
        train_mape = []
        train_rmse = []
        t1 = time.time()
        dataloader['train_loader'].shuffle()
        for iter, (x, y) in enumerate(dataloader['train_loader'].get_iterator()):
            trainx, trainy, trainycov = to_model_inputs(x, y)
            metrics = engine.train(trainx, trainy, trainycov)
            train_loss.append(metrics[0])
            train_mape.append(metrics[1])
            train_rmse.append(metrics[2])
            if iter % args.print_every == 0 :
                log = 'Iter: {:03d}, Train Loss: {:.4f}, Train MAPE: {:.4f}, Train RMSE: {:.4f}'
                print(log.format(iter, train_loss[-1], train_mape[-1], train_rmse[-1]),flush=True)
        t2 = time.time()
        train_time.append(t2-t1)
        #validation
        valid_loss = []
        valid_mape = []
        valid_rmse = []


        s1 = time.time()
        for iter, (x, y) in enumerate(dataloader['val_loader'].get_iterator()):
            testx, testy, testycov = to_model_inputs(x, y)
            metrics = engine.eval(testx, testy, testycov)
            valid_loss.append(metrics[0])
            valid_mape.append(metrics[1])
            valid_rmse.append(metrics[2])
        s2 = time.time()
        log = 'Epoch: {:03d}, Inference Time: {:.4f} secs'
        print(log.format(i,(s2-s1)))
        val_time.append(s2-s1)
        mtrain_loss = np.mean(train_loss)
        mtrain_mape = np.mean(train_mape)
        mtrain_rmse = np.mean(train_rmse)

        mvalid_loss = np.mean(valid_loss)
        mvalid_mape = np.mean(valid_mape)
        mvalid_rmse = np.mean(valid_rmse)
        his_loss.append(mvalid_loss)

        log = 'Epoch: {:03d}, Train Loss: {:.4f}, Train MAPE: {:.4f}, Train RMSE: {:.4f}, Valid Loss: {:.4f}, Valid MAPE: {:.4f}, Valid RMSE: {:.4f}, Training Time: {:.4f}/epoch'
        print(log.format(i, mtrain_loss, mtrain_mape, mtrain_rmse, mvalid_loss, mvalid_mape, mvalid_rmse, (t2 - t1)),flush=True)
        torch.save(engine.model.state_dict(), args.save+"_epoch_"+str(i)+"_"+str(round(mvalid_loss,2))+".pth")

        # --- STIGNF: learning-rate schedule and early stopping (both off by default)
        if scheduler is not None:
            scheduler.step()
            print('Learning rate for the next epoch: {:.6g}'.format(engine.optimizer.param_groups[0]['lr']), flush=True)
        if mvalid_loss < best_valid:
            best_valid, epochs_since_best = mvalid_loss, 0
        else:
            epochs_since_best += 1
        if args.patience > 0 and epochs_since_best >= args.patience:
            print('Early stopping: no lower validation loss for {} epochs'.format(args.patience), flush=True)
            break
    print("Average Training Time: {:.4f} secs/epoch".format(np.mean(train_time)))
    print("Average Inference Time: {:.4f} secs".format(np.mean(val_time)))

    #testing
    bestid = np.argmin(his_loss)
    engine.model.load_state_dict(torch.load(args.save+"_epoch_"+str(bestid+1)+"_"+str(round(his_loss[bestid],2))+".pth"))
    engine.model.eval()  # --- STIGNF: explicit; the last validation pass had already put the model in eval mode


    outputs = []
    realy = torch.Tensor(dataloader['y_test']).to(device)
    realy = realy.transpose(1,3)[:,0,:,:]

    t_test = time.time()  # --- STIGNF: time to predict the whole test set (for the cost comparison)
    for iter, (x, y) in enumerate(dataloader['test_loader'].get_iterator()):
        testx, _, testycov = to_model_inputs(x, y)
        with torch.no_grad():
            preds = engine.predict(testx, testycov).transpose(1,3)  # --- STIGNF: was engine.model(testx)
        outputs.append(preds.squeeze(1))  # --- STIGNF: squeeze only the size-1 channel axis (safe for batch size 1)

    yhat = torch.cat(outputs,dim=0)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)  # wait for the GPU to finish before reading the clock
    print("Test-set prediction time: {:.4f} secs".format(time.time() - t_test))
    yhat = yhat[:realy.size(0),...]


    print("Training finished")
    print("The valid loss on best model is", str(round(his_loss[bestid],4)))


    amae = []
    amape = []
    armse = []
    for i in range(12):
        pred = scaler.inverse_transform(yhat[:,:,i])
        real = realy[:,:,i]
        metrics = util.metric(pred,real)
        log = 'Evaluate best model on test data for horizon {:d}, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'
        print(log.format(i+1, metrics[0], metrics[1], metrics[2]))
        amae.append(metrics[0])
        amape.append(metrics[1])
        armse.append(metrics[2])

    log = 'On average over 12 horizons, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'
    print(log.format(np.mean(amae),np.mean(amape),np.mean(armse)))
    torch.save(engine.model.state_dict(), args.save+"_exp"+str(args.expid)+"_best_"+str(round(his_loss[bestid],2))+".pth")
    # --- STIGNF: peak GPU memory for the cost comparison (training and testing together)
    if device.type == 'cuda':
        print('Peak GPU memory allocated: {:.3f} GB'.format(torch.cuda.max_memory_allocated(device) / 1024 ** 3))



if __name__ == "__main__":
    t1 = time.time()
    main()
    t2 = time.time()
    print("Total time spent: {:.4f}".format(t2-t1))
