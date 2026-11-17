import util
import argparse
from model import *
from engine import build_model  # --- STIGNF: same model factory as train.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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
parser.add_argument('--checkpoint',type=str,help='')
parser.add_argument('--plotheatmap',type=str,default='True',help='')
# --- STIGNF: the same model options as train.py, so any checkpoint can be rebuilt and tested
parser.add_argument('--dynamicadj', action='store_true', help='use input-conditioned dynamic adjacency')
parser.add_argument('--model', type=str, default='gwnet', choices=['gwnet', 'stignf'])
parser.add_argument('--adptype', type=str, default='linear', choices=['linear', 'nonlinear'])
parser.add_argument('--adp_dim', type=int, default=None)
parser.add_argument('--se_path', type=str, default=None)
parser.add_argument('--d_model', type=int, default=64)
parser.add_argument('--num_heads', type=int, default=8)
parser.add_argument('--enc_layers', type=int, default=1)
parser.add_argument('--dec_layers', type=int, default=1)
parser.add_argument('--tcnn_kernels', type=int, nargs=2, default=[3, 2])
parser.add_argument('--steps_per_day', type=int, default=288)
parser.add_argument('--no_dow', action='store_true')
parser.add_argument('--test_file', type=str, default=None,
                    help='optional .npz to evaluate instead of <data>/test.npz, e.g. a weekend test subset')


args = parser.parse_args()




def main():
    device = torch.device(args.device)

    _, _, adj_mx = util.load_adj(args.adjdata,args.adjtype)
    supports = [torch.tensor(i).to(device) for i in adj_mx]
    if args.randomadj:
        adjinit = None
    else:
        adjinit = supports[0]

    if args.aptonly:
        supports = None

    # --- STIGNF: build the model exactly as train.py did (the old line built a plain gwnet,
    # so checkpoints trained with --dynamicadj could not be loaded)
    stignf_kwargs = None
    if args.model == 'stignf':
        stignf_kwargs = dict(se=util.load_se(args.se_path, args.num_nodes), in_len=args.seq_length,
                             d_model=args.d_model, num_heads=args.num_heads, adp_dim=args.adp_dim,
                             enc_layers=args.enc_layers, dec_layers=args.dec_layers,
                             kernel_sizes=tuple(args.tcnn_kernels), steps_per_day=args.steps_per_day,
                             use_dow=not args.no_dow, in_dim=1)
    adp_dim = args.adp_dim if args.adp_dim is not None else 10
    model = build_model(args.model, device, args.num_nodes, args.dropout, supports, args.gcn_bool,
                        args.addaptadj, adjinit, args.in_dim, args.seq_length, args.nhid,
                        dynamicadj=args.dynamicadj, adptype=args.adptype, adp_dim=adp_dim,
                        stignf_kwargs=stignf_kwargs)
    model.to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()


    print('model load successfully')

    dataloader = util.load_dataset(args.data, args.batch_size, args.batch_size, args.batch_size)
    scaler = dataloader['scaler']   # always the TRAINING statistics of --data

    # --- STIGNF: optionally evaluate on another test file (normalised with the same training scaler)
    if args.test_file is not None:
        test_npz = np.load(args.test_file)
        x_test, y_test = test_npz['x'].copy(), test_npz['y']
        x_test[..., 0] = scaler.transform(x_test[..., 0])
        test_loader = util.DataLoader(x_test, y_test, args.batch_size)
        print('evaluating on', args.test_file, 'with', x_test.shape[0], 'windows')
    else:
        y_test = dataloader['y_test']
        test_loader = dataloader['test_loader']

    outputs = []
    realy = torch.Tensor(y_test).to(device)
    realy = realy.transpose(1,3)[:,0,:,:]

    for iter, (x, y) in enumerate(test_loader.get_iterator()):
        testx = torch.Tensor(x).to(device)
        testx = testx.transpose(1,3)
        testy = torch.Tensor(y).to(device).transpose(1,3)
        with torch.no_grad():
            if args.model == 'stignf':
                preds = model(testx, testy[:, 1:, :, :]).transpose(1,3)
            else:
                preds = model(testx[:, :args.in_dim]).transpose(1,3)
        outputs.append(preds.squeeze(1))

    yhat = torch.cat(outputs,dim=0)
    yhat = yhat[:realy.size(0),...]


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


    # --- STIGNF: heat map of whichever adaptive graph the model has (the old code assumed nodevec1/nodevec2)
    adp = None
    if args.model == 'stignf':
        adp = model.adaptive_graph()
    elif args.gcn_bool and args.addaptadj:
        adp = model.adaptive_adj()
    if args.plotheatmap == "True" and adp is not None:
        adp = adp.cpu().detach().numpy()
        adp = adp*(1/np.max(adp))
        df = pd.DataFrame(adp)
        sns.heatmap(df, cmap="RdYlBu")
        plt.savefig("./emb"+ '.pdf')

    y12 = realy[:,99,11].cpu().detach().numpy()
    yhat12 = scaler.inverse_transform(yhat[:,99,11]).cpu().detach().numpy()

    y3 = realy[:,99,2].cpu().detach().numpy()
    yhat3 = scaler.inverse_transform(yhat[:,99,2]).cpu().detach().numpy()

    df2 = pd.DataFrame({'real12':y12,'pred12':yhat12, 'real3': y3, 'pred3':yhat3})
    df2.to_csv('./wave.csv',index=False)


if __name__ == "__main__":
    main()
